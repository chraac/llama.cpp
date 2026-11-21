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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// gaudi-bringup.cpp — the H3b card bring-up ladder as one executable (plan
// §H3b): each rung is a subcommand printing machine-greppable
// "[RUNG n PASS/FAIL]" lines, nonzero exit on failure. The same subcommands
// run against the CI stub (GGML_GAUDI_FAKE) where they validate structure
// only — the stub deliberately does not model the QMAN/TPC engines, so TPC
// rungs assert the journaled packet sequences instead of device state.
//
// Rungs (h3-oracle-notes.md §9):
//   smoke        (1) hlthunk open/count/hw_ip/version + NOP CB on the TPC qid
//   load_and_exe (2) device-resident mini-CB, LOAD_AND_EXE + fence (+debugfs)
//   tcl_readback (3) candidate TCL descriptor sequence (+debugfs compare)
//   add_launch   (4) full add_f32: ELF upload + operands + CP_DMA launch +
//                      d2h + CPU compare   <- exit criteria minus wiring
//   sob_chain    (5) SOB signal -> armed monitor -> dependent CB
//   full             all of the above in order
//
// Usage: gaudi-bringup <rung> [--timeout-us N] [--qid N] [--dump]
//                      [--stub <libggml-gaudi-stub.so>]
// Card runbook: see --help; debugfs readbacks (rungs 2-3) need root.

#include "../gaudi-hlthunk-session.h"
#include "../gaudi-kernel-loader.h"
#include "../gaudi-launch.h"
#include "../gaudi-sched-arc.h"

#include "ggml.h"  // fp16 helpers for the q8_perf fixture

#include "../gaudi-cb.h"
#include "../gaudi-ecb-list.h"
#include "../gaudi-host-map.h"
#include "../gaudi-hlthunk-shim.h"
#include "../gaudi-mme-desc.h"
#include "../gaudi-scal-init.h"
#include "../gaudi-scal-stream.h"
#include "../gaudi-scal-sync.h"
#include "../gaudi-timing.h"
#include "../gaudi-tpc-desc.h"
#include "../gaudi-tpc-elf.h"
#include "../test_stubs/hlthunk_stub_journal.h"
// vendored HabanaLabs uapi layout: anonymous struct/union members trip
// -Wpedantic; suppress at the include, keep the file upstream-verbatim
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include "../vendor/gaudi2_packets.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

using namespace ggml::gaudi;
using namespace ggml::gaudi::cb;

namespace {

uint64_t g_timeout_us = 5ull * 1000 * 1000;
uint32_t g_qid_override = 0;
bool     g_dump         = false;
int      g_fd_override = 0;  // set by a rung that already holds the device (fw_config_eng chain)
std::string g_fw_dir;  // --fw-dir (default /opt/habanalabs/engines_fw)

// The env helpers are defined far below (they serve every rung), but rungs
// declared above them use them too; rung_sob_fence0 carried a local forward
// declaration for that reason and rung_arc_queue had none, which broke the
// build when it gained GAUDI_ARCQ_NOPUSH. One declaration here serves all.
int rung_mme_hello_mul();  // defined below; chained from fw_config_eng to test the MME completion FW in the process that loaded it
uint32_t env_u32(const char * name, uint32_t dflt);
bool     env_flag(const char * name);
bool     env_flag_default_on(const char * name);

// ---- stub journal (null when running against the real library) -------------

struct journal_api {
    decltype(&ggml_gaudi_stub_journal_count) count = nullptr;
    decltype(&ggml_gaudi_stub_journal_get)   get   = nullptr;
    decltype(&ggml_gaudi_stub_journal_reset) reset = nullptr;
};

journal_api journal() {
    journal_api j;
    if (!gaudi_hlthunk_is_stub()) {
        return j;
    }
    void * h = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
    if (h == nullptr) {
        return j;
    }
    j.count = (decltype(j.count)) dlsym(h, "ggml_gaudi_stub_journal_count");
    j.get   = (decltype(j.get)) dlsym(h, "ggml_gaudi_stub_journal_get");
    j.reset = (decltype(j.reset)) dlsym(h, "ggml_gaudi_stub_journal_reset");
    return j;
}

bool on_stub() {
    return gaudi_hlthunk_is_stub();
}

// ---- helpers ----------------------------------------------------------------

void dump_cb(const char * tag, const void * data, size_t size) {
    if (!g_dump) {
        return;
    }
    printf("%s (%zu bytes):\n", tag, size);
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < size; i += 16) {
        printf("  %04zx:", i);
        for (size_t k = 0; k < 16 && i + k < size; k++) {
            printf(" %02x", p[i + k]);
        }
        printf("\n");
    }
}

// one submission with N chunks (multi-chunk is the rung-5 shape) through the
// session — transport per GAUDI_SUBMIT: sched-ARC envelope (default) or
// legacy CS chunks
bool submit_chunks(hlthunk_session & s, hlthunk_session::cb_buffer * cbs, const uint32_t * payloads,
                   const uint32_t * qids, uint32_t n) {
    // multi-chunk groups must land on one queue (a single monitor arm covers
    // the group); pick the first qid
    for (uint32_t i = 1; i < n; i++) {
        if (qids[i] != qids[0]) {
            printf("  diag: multi-chunk group spans queues (%u vs %u)\n", qids[i], qids[0]);
            return false;
        }
    }
    const uint32_t qid = g_qid_override ? g_qid_override : qids[0];

    const uint64_t seq = s.submit_group(cbs, payloads, n, qid);
    if (seq == 0) {
        printf("  diag: submit failed qid=%u transport=%s\n", qid,
               gaudi_submit_transport_from_env() == submit_transport::sched_arc ? "sched-arc" : "legacy");
        return false;
    }

    uint32_t status = 0xFFFF;
    if (!s.wait(seq, g_timeout_us, &status)) {
        printf("  diag: wait seq=%llu status=%u (0=completed 1=busy)\n", (unsigned long long) seq, status);
        return false;
    }
    return true;
}

bool submit_one(hlthunk_session & s, hlthunk_session::cb_buffer & cb, uint32_t payload, uint32_t qid) {
    return submit_chunks(s, &cb, &payload, &qid, 1);
}

uint32_t count_op(const ggml_gaudi_stub_journal_entry * e, uint8_t opcode) {
    if (e == nullptr) {
        return 0;
    }
    const uint32_t n = e->num_packets < GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS ? e->num_packets :
                                                                                 GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS;
    uint32_t c = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (e->opcodes[i] == opcode) {
            c++;
        }
    }
    return c;
}

// ---- rungs -------------------------------------------------------------------

// ① open/probe + NOP CB on the TPC queue
int rung_smoke() {
    const int count = hlthunk_get_device_count(HLTHUNK_DEVICE_DONT_CARE);
    printf("device count (GAUDI2): %d\n", count);
    if (count <= 0) {
        printf("[RUNG 1 FAIL] no devices\n");
        return 1;
    }

    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[RUNG 1 FAIL] open failed\n");
        return 1;
    }

    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[RUNG 1 FAIL] session attach failed\n");
        return 1;
    }

    hlthunk_hw_ip_info hw = s.hw_ip();
    printf("card: %s  dram: %llu MB  tpcs: %llu  pdma_user_ch: %llx\n", hw.card_name,
           (unsigned long long) (hw.dram_size >> 20), (unsigned long long) hw.tpc_enabled_mask_ext,
           (unsigned long long) hw.pdma_user_owned_ch_mask);
    printf("hlthunk version: %s (expected train %s)\n", gaudi_hlthunk_version(), GAUDI_HLTHUNK_EXPECTED_TRAIN);
    if (!gaudi_hlthunk_version_check()) {
        printf("WARN: version-train mismatch (GGML_GAUDI_STRICT_VERSION=1 makes this fatal)\n");
    }

    cb::builder b;
    b.nop();
    // NO fence here (removed 2026-10-30): the H3 form carried the test core's
    // Fence(0,1,1), but on a device whose QMAN fence counters were never
    // initialised (no scal/FW init) the CS never retires — the rung reports
    // `wait seq=1 status=1 (busy)` and exiting with the CS live makes the driver
    // reset the card. The shipped launch path never fences (see the packet-order
    // note in gaudi-tpc-desc.h), so the rung does not either.
    // real-HW hygiene: the reference suite never submits < 0x1000; pad with
    // NOPs to 4K so the QMAN fetch never sees a short/tail-truncated CB
    b.align_to(4096);

    hlthunk_session::cb_buffer cb;
    if (!s.alloc_cb(cb, b.bytes().size())) {
        printf("[RUNG 1 FAIL] CB alloc\n");
        return 1;
    }
    memcpy(cb.host, b.bytes().data(), b.bytes().size());
    dump_cb("rung-1 NOP CB", cb.host, b.bytes().size());

    const bool ok = submit_one(s, cb, (uint32_t) b.bytes().size(), s.launch_qid());
    s.free_cb(cb);
    if (!ok) {
        printf("[RUNG 1 FAIL] NOP CB submit/wait\n");
        return 1;
    }
    const bool sched = gaudi_submit_transport_from_env() == submit_transport::sched_arc;
    if (sched) {
        printf("[RUNG 1 PASS] open + hw_ip + NOP CB on qid %u via sched-ARC envelope "
               "(debug-ioctl carrier; CQ counter=%llu sob=%u mon=%u cq=%u)\n",
               s.launch_qid(), (unsigned long long) s.completion().cq_counter(), s.completion().sob_id(),
               s.completion().mon_id(), s.completion().cq_id());
    } else {
        printf("[RUNG 1 PASS] open + hw_ip + NOP CB on qid %u via legacy CS chunks\n", s.launch_qid());
    }
    return 0;
}

// ② device-resident mini-CB loaded and executed via LOAD_AND_EXE
int rung_load_and_exe() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[RUNG 2 FAIL] no session\n");
        return 1;
    }

    // mini-CB: a WREG32 of a known constant to the TCL-window base (the
    // debugfs readback target; adjust once rung 3 pins the window)
    static constexpr uint32_t SCRATCH_REG  = 0xF00;
    static constexpr uint32_t SCRATCH_VAL  = 0xCAFEBABE;

    cb::builder mini;
    mini.wreg32(SCRATCH_REG, SCRATCH_VAL);
    mini.fence(0, 1, 1);

    // mini-CB storage: device DRAM (uploaded via the copy channel)
    const uint64_t handle = hlthunk_device_memory_alloc(fd, mini.bytes().size(), 0, true, false);
    const uint64_t dev    = handle != 0 ? hlthunk_device_memory_map(fd, handle, 0) : 0;
    if (dev == 0 || !s.copy_h2d(dev, mini.bytes().data(), mini.bytes().size())) {
        printf("[RUNG 2 FAIL] mini-CB upload\n");
        return 1;
    }
    dump_cb("rung-2 mini-CB", mini.bytes().data(), mini.bytes().size());

    // main CB: LOAD_AND_EXE(dev, load=1, exe=1, dst=1) + fence
    cb::builder main_b;
    main_b.load_and_exe(dev, /*load*/ true, /*exe*/ true, /*dst*/ true);
    main_b.fence(0, 1, 1);

    hlthunk_session::cb_buffer cb;
    if (!s.alloc_cb(cb, main_b.bytes().size())) {
        printf("[RUNG 2 FAIL] CB alloc\n");
        return 1;
    }
    memcpy(cb.host, main_b.bytes().data(), main_b.bytes().size());
    dump_cb("rung-2 main CB", cb.host, main_b.bytes().size());

    const journal_api j  = journal();
    const bool        ok = submit_one(s, cb, (uint32_t) main_b.bytes().size(), s.launch_qid());
    s.free_cb(cb);
    if (!ok) {
        printf("[RUNG 2 FAIL] LOAD_AND_EXE submit/wait\n");
        return 1;
    }

    if (on_stub()) {
        const ggml_gaudi_stub_journal_entry * e = j.get(j.count() - 1);
        if (e == nullptr || count_op(e, PACKET_LOAD_AND_EXE) != 1) {
            printf("[RUNG 2 FAIL] stub: LOAD_AND_EXE not journaled\n");
            return 1;
        }
        printf("[RUNG 2 PASS] (stub: structure only — no TPC model)\n");
        return 0;
    }

    // card: verify the scratch write via debugfs (root); print the target
    printf("[RUNG 2 PASS] LOAD_AND_EXE submitted (verify: debugfs read of the scratch reg — run as root:\n");
    printf("  cat /sys/kernel/debug/habanalabs/accel0/<tpc cfg dump> and look for 0x%08x @ 0x%x)\n", SCRATCH_VAL,
           SCRATCH_REG);
    return 0;
}

// ③ candidate TCL descriptor sequence + readback instructions
int rung_tcl_readback() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[RUNG 3 FAIL] no session\n");
        return 1;
    }

    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 64;
        d.tensors[i].element_size = 4;
    }

    // the candidate sequence: the launch template's TCL section, alone
    const cb::launch_cb tmpl  = cb::build_launch_cb(d, 0xF00, 0x1000);
    const size_t        tcl_len = tmpl.bytes.size();  // whole CB (fence..align)

    hlthunk_session::cb_buffer cb;
    if (!s.alloc_cb(cb, tcl_len)) {
        printf("[RUNG 3 FAIL] CB alloc\n");
        return 1;
    }
    memcpy(cb.host, tmpl.bytes.data(), tcl_len);
    dump_cb("rung-3 TCL candidate CB", cb.host, tcl_len);

    const journal_api j = journal();
    const bool ok = submit_one(s, cb, (uint32_t) tcl_len, s.launch_qid());
    s.free_cb(cb);
    if (!ok) {
        printf("[RUNG 3 FAIL] TCL CB submit/wait\n");
        return 1;
    }

    if (on_stub()) {
        const ggml_gaudi_stub_journal_entry * e = j.get(j.count() - 1);
        if (e == nullptr || count_op(e, PACKET_WREG_BULK) < 3) {
            printf("[RUNG 3 FAIL] stub: TCL writes not journaled\n");
            return 1;
        }
        printf("[RUNG 3 PASS] (stub: structure only, NO hardware evidence)\n");
        return 0;
    }

    printf("[RUNG 3 PASS-seq] submitted — now compare vs hardware (root):\n");
    printf("  EML KERNEL_TENSOR blocks (h3-oracle-notes.md §6): per-tensor 20 words, stride 0x50\n");
    printf("  expected dims/element_size/base words per the dumped CB above; regen goldens with\n");
    printf("  GAUDI_CB_GOLDEN_REGEN=1 once the layout matches\n");
    return 0;
}

// ④ full add_f32 through the real launcher: exit criteria minus the wiring
int rung_add_launch() {
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr) {
        printf("[RUNG 4 FAIL] no hlthunk launcher\n");
        return 1;
    }

    // operands on the device: a+b via ggml_add_f32
    static constexpr uint32_t N = 64;
    float a[N], b[N], ref[N];
    for (uint32_t i = 0; i < N; i++) {
        a[i]   = (float) i * 0.5f;
        b[i]   = (float) (N - i) * 0.25f;
        ref[i] = a[i] + b[i];
    }

    // device operands: device VAs are global, so a separate fd/session for
    // the operand buffers works alongside the launcher's own
    const int       fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session sess;
    if (fd < 0 || !sess.attach(fd)) {
        printf("[RUNG 4 FAIL] operand session\n");
        return 1;
    }

    const uint64_t in_h  = hlthunk_device_memory_alloc(fd, sizeof(a) * 3, 0, true, false);
    const uint64_t in_va = in_h != 0 ? hlthunk_device_memory_map(fd, in_h, 0) : 0;
    if (in_va == 0) {
        printf("[RUNG 4 FAIL] operand alloc\n");
        return 1;
    }
    const uint64_t a_va = in_va;
    const uint64_t b_va = in_va + sizeof(a);
    const uint64_t y_va = in_va + sizeof(a) * 2;

    if (!sess.copy_h2d(a_va, a, sizeof(a)) || !sess.copy_h2d(b_va, b, sizeof(b))) {
        printf("[RUNG 4 FAIL] operand upload\n");
        return 1;
    }

    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.index_space[0]     = (N + 63) / 64;  // work items (64 lanes each)
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    d.tensors[0]         = { a_va, { N, 0, 0, 0, 0 }, 4, {} };
    d.tensors[1]         = { b_va, { N, 0, 0, 0, 0 }, 4, {} };
    d.tensors[2]         = { y_va, { N, 0, 0, 0, 0 }, 4, {} };

    const journal_api j  = journal();
    const uint32_t    j0 = j.count ? j.count() : 0;
    if (l->launch(d) != 0) {
        printf("[RUNG 4 FAIL] launch\n");
        return 1;
    }

    if (on_stub()) {
        // the stub cannot execute the TPC: structural PASS only
        bool saw_upload = false, saw_launch = false;
        for (uint32_t i = j0; i < j.count(); i++) {
            const ggml_gaudi_stub_journal_entry * e = j.get(i);
            if (e != nullptr && e->opcodes[0] == PACKET_LIN_DMA && e->lin_dma_size >= 512) {
                saw_upload = true;
            }
            if (e != nullptr && count_op(e, PACKET_WREG_BULK) >= 1) {
                saw_launch = true;  // the descriptor bulk is the launch signature
            }
        }
        if (!saw_upload || !saw_launch) {
            printf("[RUNG 4 FAIL] stub: upload/launch not journaled\n");
            return 1;
        }
        printf("[RUNG 4 PASS] (stub: structure only — numeric ADD is card-only)\n");
        return 0;
    }

    float y[N] = {};
    if (!sess.copy_d2h(y, y_va, sizeof(y))) {
        printf("[RUNG 4 FAIL] result download\n");
        return 1;
    }
    uint32_t bad = 0;
    for (uint32_t i = 0; i < N; i++) {
        if (y[i] != ref[i]) {
            if (bad < 4) {
                printf("  y[%u]=%f ref=%f\n", i, (double) y[i], (double) ref[i]);
            }
            bad++;
        }
    }
    if (bad != 0) {
        printf("[RUNG 4 FAIL] %u/%u mismatches\n", bad, N);
        return 1;
    }
    printf("[RUNG 4 PASS] add_f32 on device, %u/%u exact\n", N - bad, N);
    return 0;
}

// ⑤ SOB signal -> armed monitor -> dependent second CB (one CS, two chunks)
int rung_sob_chain() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[RUNG 5 FAIL] no session\n");
        return 1;
    }

    // CB1 (TPC qid): arm monitor on SOB group 3, inc SOB 0x10, fence
    // CB2 (TPC qid): SOB set + fence — submitted in the SAME CS so the
    // queue order + monitor arming is exercised end to end
    cb::builder b1;
    b1.msg_short_monitor_arm(0x20, /*sync_group*/ 3, /*mask*/ 0xFF, /*threshold*/ 1);
    b1.msg_short_sob(0x10, 1, sob_op::inc);
    b1.fence(0, 1, 1);

    cb::builder b2;
    b2.msg_short_sob(0x10, 0, sob_op::set);
    b2.fence(0, 1, 1);

    hlthunk_session::cb_buffer cbs[2];
    const uint32_t payloads[2] = { (uint32_t) b1.bytes().size(), (uint32_t) b2.bytes().size() };
    if (!s.alloc_cb(cbs[0], payloads[0]) || !s.alloc_cb(cbs[1], payloads[1])) {
        printf("[RUNG 5 FAIL] CB alloc\n");
        return 1;
    }
    memcpy(cbs[0].host, b1.bytes().data(), payloads[0]);
    memcpy(cbs[1].host, b2.bytes().data(), payloads[1]);
    dump_cb("rung-5 CB1", cbs[0].host, payloads[0]);
    dump_cb("rung-5 CB2", cbs[1].host, payloads[1]);

    const uint32_t qids[2] = { s.launch_qid(), s.launch_qid() };
    const journal_api j     = journal();
    const uint32_t    j0    = j.count ? j.count() : 0;
    const bool ok = submit_chunks(s, cbs, payloads, qids, 2);
    s.free_cb(cbs[0]);
    s.free_cb(cbs[1]);
    if (!ok) {
        printf("[RUNG 5 FAIL] chain submit/wait\n");
        return 1;
    }

    if (on_stub()) {
        // sched transport journals the completion-DB init CB before the two
        // chunks; the last two entries are the chain's CBs
        if (j.count() - j0 < 2) {
            printf("[RUNG 5 FAIL] stub: expected 2 journaled CBs\n");
            return 1;
        }
        const ggml_gaudi_stub_journal_entry * e1 = j.get(j.count() - 2);
        const ggml_gaudi_stub_journal_entry * e2 = j.get(j.count() - 1);
        if (e1 == nullptr || e2 == nullptr || count_op(e1, PACKET_MSG_SHORT) < 2 ||
            count_op(e2, PACKET_MSG_SHORT) < 1) {
            printf("[RUNG 5 FAIL] stub: chain SOB packets not journaled\n");
            return 1;
        }
        printf("[RUNG 5 PASS] (stub: structure only)\n");
        return 0;
    }
    printf("[RUNG 5 PASS] SOB/monitor chain completed\n");
    return 0;
}

// Host read of a cfg-space dword: HL_DEBUG_OP_READBLOCK (1032) ->
// hl_read_memory_block -> hl_access_cfg_region. The 0x12345 returned for a
// register whose GLBL_PRIV bit is clear is a *simulator* rule
// (support_glbl_priv_fetch); silicon does RREG32(addr - region_base) and
// returns whatever is there, so 0x12345 may be real data. Needs debug mode
// first.
static bool gaudi_cfg_read(int fd, uint64_t addr, uint32_t * value) {
    hl_debug_args mode{};
    mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
    mode.enable = 1;
    if (hlthunk_debug(fd, &mode) != 0) {
        return false;
    }
    hl_debug_params_read_block rb{};
    rb.cfg_address  = addr;
    rb.user_address = (uint64_t) (uintptr_t) value;
    rb.size         = sizeof(*value);
    rb.flags        = 0;
    hl_debug_args rd{};
    rd.op         = GAUDI_HL_DEBUG_OP_READBLOCK;
    rd.input_ptr  = (uint64_t) (uintptr_t) &rb;
    rd.input_size = sizeof(rb);
    return hlthunk_debug(fd, &rd) == 0;
}

// Enable the driver's debug mode. READBLOCK (and SCHED_SUBMIT_BUF) reject with
// EPERM until this has run once on the fd; gaudi_cfg_read above re-enables it on
// every call, so this exists only for callers that issue many block reads and
// want one mode ioctl, not one per read.
static bool gaudi_cfg_set_mode(int fd) {
    hl_debug_args mode{};
    mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
    mode.enable = 1;
    return hlthunk_debug(fd, &mode) == 0;
}

// One HL_DEBUG_OP_READBLOCK ioctl for `size` bytes of cfg space into `out`.
// The driver (habanalabs_ioctl.c:356) requires 4-byte alignment and
// size <= HL_DEBUG_MAX_READ_BLOCK_SIZE (16 KB); both are enforced here, so a
// caller can never hand the ioctl an over-cap or misaligned request. The
// caller must already have enabled debug mode (gaudi_cfg_set_mode) — unlike
// gaudi_cfg_read, this does not repeat the SET_MODE ioctl per call.
static bool gaudi_cfg_read_block(int fd, uint64_t addr, void * out, uint32_t size) {
    if (size == 0 || size > 0x4000u || (size & 3u) != 0 || (addr & 3ull) != 0) {
        return false;
    }
    hl_debug_params_read_block rb{};
    rb.cfg_address  = addr;
    rb.user_address = (uint64_t) (uintptr_t) out;
    rb.size         = size;
    rb.flags        = 0;
    hl_debug_args rd{};
    rd.op         = GAUDI_HL_DEBUG_OP_READBLOCK;
    rd.input_ptr  = (uint64_t) (uintptr_t) &rb;
    rd.input_size = sizeof(rb);
    return hlthunk_debug(fd, &rd) == 0;
}

// ⑤b sob_fence0 (S26, 2026-11-04): the arm needs its CONFIG. Rung 5 arms a
// monitor on an SOB and fences on CP fence 0, but never writes the monitor's
// config word — the monitor then has no action and nothing increments the
// fence counter (measured today: CS stays BUSY, h46's negative). The vendor's
// WaitForSemaphore is MonitorSetup + MonitorArm + Fence, and its action table
// (MonitorArm::Print) names exactly one: "then write 1 to fence0".
//
// This rung emits that action with the register layouts vendored in
// vendor/asic_reg/gaudi2/{sob_objs_regs.h,dcore0_tpc0_qm_regs.h}:
//   payload addr/data -> MON_PAY_ADDRL/H/DATA_0 + 4*mon   (the LBW the monitor does)
//   config            -> MON_CONFIG_0 + 4*mon, lbw_en=1, wr_num_minus_1=0
//   arm               -> MON_ARM_0 + 4*mon, sid/mask for SOB, sop=1 (==)
//   stall             -> packet_fence{id=f, dec=1, target=1}
// and the producer is a plain `msg_short_sob(..., inc)` on a second queue, so
// the CS can only retire if the cross-queue SOB reached the arm threshold.
//
//   GAUDI_S26_QID_X/Y     consumer / producer queue (default 132/136 — one
//                         dcore3 TPC QMAN, two of its streams). The fence id,
//                         the QMAN and the SM all derive from QID_X.
//   GAUDI_S26_FENCE_ADDR  payload target. Default is the vendor's
//                         getCPFenceOffset(QID_X, fence): the consumer QMAN's
//                         DCCM window (dcore*0x200000 + tpc*0x10000) + 0xA000
//                         (QMAN_DCCM_WINDOW) + 0x290 + 0x14*fence + 4*stream.
//   GAUDI_S26_MON/SOB     SM ids (default: the process-wide pools)
//   GAUDI_S26_NOINC=1     control: drop the producer chunk (the fence must NOT
//                         retire -> the CS stays busy -> one reset per arm)
//   GAUDI_S26_LBWPROBE=1  the positive control, no packet_fence: monitor A's
//                         action writes 1 to GAUDI_S26_TARGET=fence | an SOB,
//                         monitor B observes. A fence target is then read back
//                         from the host (HL_DEBUG_OP_READBLOCK; 0x12345 may
//                         be a real value) — the only
//                         form that measures the LBW-to-register hop without
//                         risking a wedge.
//   Card-proven 2026-11-04: `lbw=1 before=0x00000000 after=0x00000001` at
//   0x1000007FFC60A290 — the monitor's action reaches the QMAN fence counter.
int rung_sob_fence0() {
    // env_u32/env_flag are defined further down (the fw_* rungs); this rung
    // sits with the H3 ladder, so forward-declare them and read u64 locally.
    uint32_t env_u32(const char * name, uint32_t dflt);
    bool     env_flag(const char * name);
    const auto env_u64 = [](const char * n, uint64_t d) -> uint64_t {
        const char * v = getenv(n);
        return (v != nullptr && *v != '\0') ? strtoull(v, nullptr, 0) : d;
    };

    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[S26 FAIL] no session\n");
        return 1;
    }

    const uint32_t fence = env_u32("GAUDI_S26_FENCE", 0) & 0x3;

    // The fence counter is per QMAN *and per stream*, and the wait is the
    // consumer CB's own: packet_fence{id=f} compares CP_FENCE<f>_RDATA_<stream>
    // of the QMAN that runs the CB. So the monitor's payload address (and the
    // SM it is programmed on) must come from the consumer's qid, never from a
    // dcore picked independently — arms 2/3/5 wrote dcore3's QMAN while the CB
    // ran on dcore2's (qid 96 is dcore2/tpc0, not dcore3), which on its own
    // explains those negatives without the LBW hop being wrong.
    //   vendor getCPFenceOffset(queueId, waitID) =
    //       getQMANBase(type, deviceID) + offsetof(block_qman, cp_fence<f>_rdata)
    //       + 4 * streamID                       (gaudi2/utils.cpp, isForceStreamId)
    //   getQMANBase(dcoreN tpcM) = DCOREN_TPCM_QM_DCCM + QMAN_DCCM_WINDOW
    //   offsetof: 0x290 + 0x14 * fenceId (five dwords per fence)
    const uint32_t qx        = env_u32("GAUDI_S26_QID_X",
                                       g_qid_override ? g_qid_override : gaudi2_tpc_qid(18));  // dcore3/tpc0
    const uint32_t qy        = env_u32("GAUDI_S26_QID_Y", qx + 4);
    const uint32_t q_stream  = qx % GAUDI2_PQ_PER_QMAN;
    const uint64_t qm_dccm   = scal_init_dccm_block(gaudi2_queue_to_arc_cpu(qx));
    const uint64_t qm_base   = qm_dccm + QMAN_DCCM_WINDOW;  // vendor mm*_QM_BASE
    const uint64_t fence_auto = qm_base + 0x290ull + 0x14ull * fence + 4ull * q_stream;
    const uint64_t faddr      = env_u64("GAUDI_S26_FENCE_ADDR", fence_auto);
    const uint32_t dcore0     = env_u32("GAUDI_S26_DCORE", gaudi2_qid_dcore(qx));
    const bool     noinc      = env_flag("GAUDI_S26_NOINC");

    // mon/sob come from the process-wide SM pools unless overridden: a raw id
    // may belong to the driver's own completion machinery, and the pools are
    // device-global (a stale pick corrupts the next run, not just this one).
    smsync::sm_ids & id_pool = smsync::sm_ids::instance();
    if (!id_pool.ensure(fd, dcore0, &s.hw_ip())) {
        printf("[S26 FAIL] sm id pools dcore %u\n", dcore0);
        return 1;
    }
    const smsync::sm_id_range own = id_pool.acquire(dcore0, 1);
    const uint32_t mon = env_u32("GAUDI_S26_MON", own.mon) & 0x7FF;
    const uint32_t sob = env_u32("GAUDI_S26_SOB", own.sob) & 0x1FFF;

    printf("[S26 ADDR] qid %u/%u -> ARC %u, dcore %u, stream %u; QMAN dccm 0x%llx base 0x%llx; "
           "fence %u -> 0x%llx (%s)\n",
           qx, qy, gaudi2_queue_to_arc_cpu(qx), dcore0, q_stream, (unsigned long long) qm_dccm,
           (unsigned long long) qm_base, fence, (unsigned long long) faddr,
           getenv("GAUDI_S26_FENCE_ADDR") != nullptr ? "override" : "derived from qid");

    // Host readback of a cfg-space dword: HL_DEBUG_OP_READBLOCK ->
    // hl_read_memory_block -> hl_access_cfg_region. The 0x12345 denied-register
    // rule (support_glbl_priv_fetch) is simulator-only; silicon does
    // RREG32(addr - region_base), so 0x12345 may be real data. The cfg read
    // cannot wedge the device.
    const auto read_cfg = [&](uint64_t addr, uint32_t * out) -> bool {
        return gaudi_cfg_read(fd, addr, out);
    };

    // scal's configureOneMonitor order, with msg_long at the absolute OBJS
    // addresses (the card-proven form in gaudi-scal-sync.cpp:emit_monitor):
    // config, payload hi, payload lo, data, then the arm. A msg_short would
    // truncate the 0x10000 config offset to 16 bits.
    const uint32_t dcore = dcore0;
    const uint32_t wrn   = env_u32("GAUDI_S26_WRNUM", 0) & 0x3;   // wr_num_minus_1
    const char *   lbw_s = getenv("GAUDI_S26_LBW");
    const bool     lbw   = lbw_s == nullptr || atoi(lbw_s) != 0;

    if (env_flag("GAUDI_S26_LBWPROBE")) {
        // Two-monitor chain, **no packet_fence** (a negative costs no reset):
        //   monitor A performs the ACTION  (write an SOB = 1, lbw_en from
        //                                  GAUDI_S26_LBW, default on)
        //   monitor B — the card-proven memory-payload form — watches that SOB
        //             and writes a magic word into a CB's host-mapped buffer.
        // Fires => the monitor's write reaches the SM register space, and only
        // the fence register address is in question; silent => LBW is not the
        // register-write selector.
        smsync::sm_ids & pool = smsync::sm_ids::instance();
        if (!pool.ensure(fd, dcore, &s.hw_ip())) {
            printf("[S26 FAIL] sm id pools dcore %u\n", dcore);
            return 1;
        }
        const smsync::sm_id_range ids = pool.acquire(dcore, 2);
        const uint32_t watch_sob = ids.sob, probe_sob = ids.sob + 1;
        const uint32_t mon_a = ids.mon, mon_b = ids.mon + 1;
        constexpr uint32_t MAGIC = 0x600D600Du;
        const uint32_t qxa = qx;
        const uint32_t qya = qy;

        hlthunk_session::cb_buffer obs_cb{};
        if (!s.alloc_cb(obs_cb, 64)) {
            printf("[S26 FAIL] observer buffer\n");
            return 1;
        }
        memset(obs_cb.host, 0, 64);
        volatile uint32_t * obs = (volatile uint32_t *) obs_cb.host;

        cb::builder setup;
        for (uint32_t so : { watch_sob, probe_sob }) {
            setup.msg_long(smsync::sob_addr(dcore, so), sm_objs::SOB_LONG_RESET, cb::barrier::none);
            setup.msg_long(smsync::sob_addr(dcore, so), 0, cb::barrier::none);
        }
        // GAUDI_S26_TARGET=fence aims the ACTION at CP_FENCE<f>_RDATA_<stream>
        // and reads that cfg word back from the host before/after — the write is
        // measured without any packet_fence, so a negative costs no reset.
        const char * tgt     = getenv("GAUDI_S26_TARGET");
        const bool   t_fence = tgt != nullptr && strcmp(tgt, "fence") == 0;
        uint32_t    before = 0, after = 0;
        bool        rb_before = false, rb_after = false;
        if (t_fence) {
            rb_before = read_cfg(faddr, &before);
        }

        smsync::monitor_desc a{};
        a.dcore        = dcore;
        a.mon_id       = mon_a;
        a.config       = sm_objs::mon_config_word(false, false, (uint8_t) wrn, lbw);
        a.payload_addr = t_fence ? faddr : smsync::sob_addr(dcore, probe_sob);
        a.payload_data = 1;
        smsync::emit_monitor(setup, a);
        smsync::monitor_desc b{};
        b.dcore        = dcore;
        b.mon_id       = mon_b;
        b.config       = sm_objs::mon_config_word(false, false, 0, false);
        b.payload_addr = obs_cb.device_va;
        b.payload_data = MAGIC;
        smsync::emit_monitor(setup, b);
        setup.msg_long(smsync::mon_addr(dcore, mon_a, smsync::mon_reg::arm),
                       sm_objs::mon_arm_for_sob(watch_sob, 1, true), cb::barrier::none);
        setup.msg_long(smsync::mon_addr(dcore, mon_b, smsync::mon_reg::arm),
                       sm_objs::mon_arm_for_sob(probe_sob, 1, true), cb::barrier::none);

        cb::builder inc;
        inc.msg_long(smsync::sob_addr(dcore, watch_sob), sm_objs::sob_obj_word(1, false, true),
                     cb::barrier::none);

        hlthunk_session::cb_buffer setup_cb{}, inc_cb{};
        const uint32_t pay_s = (uint32_t) setup.bytes().size();
        const uint32_t pay_i = (uint32_t) inc.bytes().size();
        const bool     alloc_ok = s.alloc_cb(setup_cb, pay_s) && s.alloc_cb(inc_cb, pay_i);
        if (!alloc_ok) {
            printf("[S26 FAIL] cb alloc\n");
            return 1;
        }
        memcpy(setup_cb.host, setup.bytes().data(), pay_s);
        memcpy(inc_cb.host, inc.bytes().data(), pay_i);
        const uint64_t seq_s = s.submit_group(&setup_cb, &pay_s, 1, qxa);
        const uint64_t seq_i = s.submit_group(&inc_cb, &pay_i, 1, qya);
        uint32_t       st    = 0xFFFF;
        const bool     ok_s  = seq_s != 0 && s.wait(seq_s, g_timeout_us, &st);
        const bool     ok_i  = seq_i != 0 && s.wait(seq_i, g_timeout_us, &st);
        uint64_t       land  = ~0ull;
        if (ok_s && ok_i) {
            const auto t0 = std::chrono::steady_clock::now();
            for (;;) {
                if (*obs == MAGIC) {
                    land = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
                    break;
                }
                if ((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count() > 2000000ull) {
                    break;
                }
                usleep(50);
            }
        }
        // disarm both monitors (an armed monitor firing into a released buffer
        // resets the card)
        cb::builder dis;
        dis.msg_long(smsync::mon_addr(dcore, mon_a, smsync::mon_reg::config), 0, cb::barrier::none);
        dis.msg_long(smsync::mon_addr(dcore, mon_b, smsync::mon_reg::config), 0, cb::barrier::none);
        hlthunk_session::cb_buffer dis_cb{};
        const uint32_t pay_d = (uint32_t) dis.bytes().size();
        if (s.alloc_cb(dis_cb, pay_d)) {
            memcpy(dis_cb.host, dis.bytes().data(), pay_d);
            s.submit_group(&dis_cb, &pay_d, 1, qxa);
            s.free_cb(dis_cb);
        }
        s.free_cb(setup_cb);
        s.free_cb(inc_cb);
        s.free_cb(obs_cb);
        if (t_fence) {
            rb_after = read_cfg(faddr, &after);
            printf("[S26 LBWPROBE fence] lbw=%d fence %u @0x%llx before=0x%08x%s after=0x%08x%s "
                   "(0x12345 may be a real value)\n",
                   (int) lbw, fence, (unsigned long long) faddr, before,
                   rb_before ? "" : " [read failed]", after, rb_after ? "" : " [read failed]");
            return (rb_before && rb_after && after == 1) ? 0 : 1;
        }
        printf("[S26 LBWPROBE %s] lbw=%d word=0x%08x land_us=%lld (dcore %u qid %u/%u mon %u/%u sob %u/%u)\n",
               land != ~0ull ? "FIRED" : "silent", (int) lbw, *obs, (long long) land, dcore, qxa, qya,
               mon_a, mon_b, watch_sob, probe_sob);
        return land != ~0ull ? 0 : 1;
    }

    // The arm and the wait are SEPARATE submissions, and the arm is waited on
    // before the wait is even submitted: a monitor compares on a write edge, so
    // an SOB increment that lands before the arm would be missed and the fence
    // would never move — indistinguishable from "the LBW cannot reach the QMAN".
    //
    // GAUDI_S26_FENCE_DEC=0 turns the retire itself into the measurement: the
    // packet does not decrement, so after retirement the counter must still
    // read 1 — a value that can only have come from the monitor's write, since
    // the counter was read as 0 before submission. (The vendor's Fence ctor
    // defaults dec to 0 too: Fence(WaitID, target, dec = 0).)
    const uint32_t fence_dec = env_u32("GAUDI_S26_FENCE_DEC", 1) & 0xF;
    uint32_t       f_before = 0, f_after = 0;
    const bool     rb_ok_b = read_cfg(faddr, &f_before);

    cb::builder arm;
    // the watch SOB must be 0 before the arm: the compare is `== 1`, and a
    // stale SOB (any previous test may have left it non-zero) never equals 1.
    // This is the two-word reset the card-proven gate uses (drop the long-SO
    // bit, then a plain 0), on the consumer's own queue so it is ordered
    // before the arm.
    arm.msg_long(smsync::sob_addr(dcore, sob), sm_objs::SOB_LONG_RESET, cb::barrier::none);
    arm.msg_long(smsync::sob_addr(dcore, sob), 0, cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::config),
                 sm_objs::mon_config_word(/*long_sob*/ false, /*cq_en*/ false, (uint8_t) wrn,
                                          /*lbw_en*/ lbw),
                 cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::pay_addrh), (uint32_t) (faddr >> 32),
                 cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::pay_addrl), (uint32_t) faddr,
                 cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::pay_data), 1, cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::arm),
                 sm_objs::mon_arm_for_sob(sob, 1, /*equal*/ true), cb::barrier::none);
    arm.nop();

    // the stall: everything after this packet in the CB waits for the fence
    cb::builder cons;
    cons.fence((uint8_t) fence, (uint8_t) fence_dec, 1);
    cons.nop();

    cb::builder prod;
    prod.msg_long(smsync::sob_addr(dcore, sob), sm_objs::sob_obj_word(1, false, true),
                  cb::barrier::none);
    prod.nop();

    hlthunk_session::cb_buffer cbs[3] = {};
    const uint32_t n_chunks = noinc ? 2u : 3u;  // arm, wait, [producer]
    const bool alloc_ok = s.alloc_cb(cbs[0], (uint32_t) arm.bytes().size()) &&
                          s.alloc_cb(cbs[1], (uint32_t) cons.bytes().size()) &&
                          (n_chunks == 2 || s.alloc_cb(cbs[2], (uint32_t) prod.bytes().size()));
    if (!alloc_ok) {
        printf("[S26 FAIL] CB alloc\n");
        return 1;
    }
    memcpy(cbs[0].host, arm.bytes().data(), arm.bytes().size());
    memcpy(cbs[1].host, cons.bytes().data(), cons.bytes().size());
    if (n_chunks == 3) {
        memcpy(cbs[2].host, prod.bytes().data(), prod.bytes().size());
    }
    dump_cb("s26 arm", cbs[0].host, (uint32_t) arm.bytes().size());
    dump_cb("s26 wait", cbs[1].host, (uint32_t) cons.bytes().size());
    if (n_chunks == 3) {
        dump_cb("s26 producer", cbs[2].host, (uint32_t) prod.bytes().size());
    }

    const uint32_t pay_a = (uint32_t) arm.bytes().size();
    const uint32_t pay_c = (uint32_t) cons.bytes().size();
    const uint32_t pay_p = (uint32_t) prod.bytes().size();

    // CS1 (arm) on the consumer's queue, waited on: after it the monitor is
    // live. CS2 (wait) on the same queue, submitted asynchronously; CS3
    // (producer SOB increment) on the other queue. CS1 and CS2 are separate
    // submissions only so the arm's retirement is observed before the wait
    // exists at all.
    uint32_t status_arm = 0xFFFF;
    const uint64_t seq_arm = s.submit_group(&cbs[0], &pay_a, 1, qx);
    const bool ok_arm = seq_arm != 0 && s.wait(seq_arm, g_timeout_us, &status_arm);
    if (!ok_arm) {
        printf("  diag: arm seq=%llu status=%u\n", (unsigned long long) seq_arm, status_arm);
        printf("[S26 FAIL] arm never retired\n");
        s.free_cb(cbs[0]);
        return 1;
    }
    // The falsifier that costs no reset: hold the producer back for
    // GAUDI_S26_PROD_DELAY_US and time the wait CB's retirement. A real gate
    // makes the retire time track the delay; a no-op fence retires at once no
    // matter how late the producer is. (NOINC still exists for the harder
    // "must never retire" arm — that one wedges the device by design.)
    const uint32_t prod_delay_us = env_u32("GAUDI_S26_PROD_DELAY_US", 0);
    const auto     t_submit      = std::chrono::steady_clock::now();
    const uint64_t seq_cons = s.submit_group(&cbs[1], &pay_c, 1, qx);
    if (prod_delay_us != 0) {
        usleep(prod_delay_us);
    }
    const uint64_t seq_prod = (n_chunks == 3) ? s.submit_group(&cbs[2], &pay_p, 1, qy) : 0;
    uint32_t status = 0xFFFF;
    const bool ok = seq_cons != 0 && (n_chunks == 2 || seq_prod != 0) &&
                    s.wait(seq_cons, g_timeout_us, &status);
    const long long retire_us = (long long) std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t_submit)
                                    .count();
    s.free_cb(cbs[0]);
    s.free_cb(cbs[1]);
    if (n_chunks == 3) {
        s.free_cb(cbs[2]);
    }
    if (!ok) {
        printf("  diag: consumer seq=%llu status=%u (0=completed) producer seq=%llu\n",
               (unsigned long long) seq_cons, status, (unsigned long long) seq_prod);
    }
    if (!ok) {
        printf("[S26 FAIL] fence never retired (mon %u, sob %u, fence %u @0x%llx, rdata before=0x%08x%s)\n",
               mon, sob, fence, (unsigned long long) faddr, f_before,
               rb_ok_b ? "" : " [read failed]");
        return 1;
    }
    const bool rb_ok_a = read_cfg(faddr, &f_after);
    printf("[S26 %s] CS retired (fence addr 0x%llx, mon %u, sob %u, fence %u, dec %u, chunks %u); "
           "CP_FENCE%u_RDATA_%u 0x%08x -> 0x%08x%s; retire_us=%lld (producer held back %u us)\n",
           noinc ? "FAIL" : "PASS", (unsigned long long) faddr, mon, sob, fence, fence_dec, n_chunks,
           fence, q_stream, f_before, f_after, rb_ok_a ? "" : " [read failed]", retire_us,
           prod_delay_us);
    // dec=0: the counter has to be standing at the monitor's value afterwards.
    if (fence_dec == 0 && rb_ok_b && rb_ok_a && f_after != 1) {
        printf("[S26 FAIL] dec=0 but the counter does not hold the monitor's write\n");
        return 1;
    }
    return noinc ? 1 : 0;
}


// ⑥ sob_monitor_gate (h46 Item 0): is there a CP-side arm -> stall -> launch
// form? The S24 dependency half assumes one. The packet set does not have an
// SOB-conditional stall: PACKET_FENCE retires on the QMAN's own
// CP_FENCE<id>_CNT (vendor/gaudi2_packets.h:210-232) and the only packet that
// moves that counter, PACKET_WAIT, adds its inc_val unconditionally after a
// fixed cycle delay (vendor/gaudi2_packets.h:299-314). msg_short_monitor_arm
// writes the SM's reg_mon_arm word (gaudi-cb.cpp:282-293,
// sob_objs_regs.h:63-75); the monitor's only output is its payload write.
//
// This rung measures the consequence, not the encoding. Two armed monitors,
// each watching its own SOB for SOB_EQUAL==1 and each writing a distinct magic
// word into a host-mapped buffer (non-CQ monitor, full-address payload — the
// encoder sm_env_check's card-proven master monitor uses):
//   fire_mon   watches SOB_FIRE   -> FIRE_MAGIC   in fire_word
//   launch_mon watches SOB_LAUNCH -> LAUNCH_MAGIC in launch_word
//
// The launch is a CP_DMA of a one-packet program that increments SOB_LAUNCH —
// the same MsgLong SOB increment sm_env_check card-proves, executed by the
// same CpDma-on-a-TPC-qid shape every rung uses. No LIN_DMA travels on a TPC
// queue (that form is measured not to execute, GAUDI_S11_SIGNAL note).
//
//   stage BEFORE: arm both -> increment SOB_FIRE -> launch.
//                 Positive control: fire_word and launch_word must BOTH land
//                 before anything in stage AFTER is interpretable.
//   stage AFTER : [re-arm][re-arm][CP_DMA] in one CB on q0, submitted async,
//                 then increment SOB_FIRE from the second queue. If
//                 launch_word lands while SOB_FIRE is still 0, the launch
//                 dispatched with the gate armed and unsatisfied: no CP-side
//                 gate exists. Repeated with the increment from a host thread.
//
//   stage BEFORE: arm -> increment (second queue, same dcore) -> launch.
//                 A monitor that has already fired must not hold the launch.
//   stage AFTER : arm+launch in ONE CB on q0, submitted async -> increment
//                 from the second queue. If launch_word lands while the
//                 watched SOB is still 0, the launch dispatched with the
//                 monitor armed and unsatisfied: no CP-side gate exists.
//                 Repeated with the increment submitted by a host thread.
//
// Guards: every wait is bounded (`wto`); there is no Fence(0,1,1) (rung 1's
// fence never retired, h11); the monitor is disarmed and the SOB zeroed
// before any buffer is unmapped (an armed monitor firing into a dead mapping
// resets the card). Distinct [SOBGATE MARK] lines bracket each stage so a
// wedge is attributable. Scope is one dcore (S9: a QMAN messages its own
// dcore's SM only), which is exactly S24's scope.
//
// The submission helpers live with the later rungs; this rung precedes them.
bool submit_program(hlthunk_session & s, const bringup_program & prog, uint32_t qid, const char * tag,
                    bool cpdma);
bool wrap_program(const cb::builder & b, bringup_program & out, const char * tag);

int rung_sob_monitor_gate() {
    constexpr uint32_t FIRE_MAGIC   = 0x600D600Du;
    constexpr uint32_t LAUNCH_MAGIC = 0xA5A5A5A5u;
    const uint64_t     wto          = 2ull * 1000 * 1000;  // per-stage bound

    printf("[SOBGATE MARK] start\n");
    // the S24 question is about the QMAN packet set, so submit the CBs
    // directly (rung_sm_env_check's transport for the same reason)
    setenv("GAUDI_SUBMIT", "legacy", 1);
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[SOBGATE FAIL] no session\n");
        return 1;
    }

    const uint32_t q0 = g_qid_override ? g_qid_override : s.launch_qid();
    // the second queue must be on q0's dcore: an SM write only retires from a
    // QMAN of the same dcore (S9, gaudi-launch-hlthunk.cpp:364-374). Search
    // rather than assume a stride (the 25th TPC sits at qid 44 on dcore0).
    uint32_t q1 = q0;
    for (uint32_t i = 0; i < GAUDI2_NUM_TPCS; i++) {
        const uint32_t q = gaudi2_tpc_qid(i);
        if (q != q0 && gaudi2_qid_dcore(q) == gaudi2_qid_dcore(q0)) {
            q1 = q;
            break;
        }
    }
    const uint32_t dcore = gaudi2_qid_dcore(q0);
    printf("[SOBGATE MARK] q0 %u q1 %u dcore %u transport %s\n", q0, q1, dcore,
           gaudi_submit_transport_from_env() == submit_transport::sched_arc ? "sched-arc" : "legacy");
    if (q1 == q0 || dcore > 3) {
        printf("[SOBGATE FAIL] no second queue on q0's dcore\n");
        return 1;
    }

    smsync::sm_ids & ids_pool = smsync::sm_ids::instance();
    if (!ids_pool.ensure(fd, dcore, &s.hw_ip())) {
        printf("[SOBGATE FAIL] sm id pools dcore %u\n", dcore);
        return 1;
    }
    // two consecutive SOBs and two consecutive monitors, all ours
    const smsync::sm_id_range ids = ids_pool.acquire(dcore, 2);
    const uint32_t fire_sob   = ids.sob;
    const uint32_t launch_sob = ids.sob + 1;
    const uint32_t fire_mon   = ids.mon;
    const uint32_t launch_mon = ids.mon + 1;
    printf("[SOBGATE MARK] sob %u/%u mon %u/%u cq %u\n", fire_sob, launch_sob, fire_mon, launch_mon,
           ids.cq);

    hlthunk_session::cb_buffer fire_cb, launch_cb, inner_cb;
    bool      monitor_setup = false;
    bool      wedged        = false;

    // Quiesce before anything is unmapped. Run on q1: if q0 is the wedged
    // queue, q1 is still a same-dcore QMAN that can reach the SM.
    auto cleanup = [&]() {
        if (monitor_setup && !wedged) {
            printf("[SOBGATE MARK] cleanup: disarm monitors + zero sobs\n");
            // config=0 disables a monitor (the arm register alone is not the
            // disarm); both SOBs we touched go back to 0
            cb::builder c;
            c.msg_long(smsync::mon_addr(dcore, fire_mon, smsync::mon_reg::config), 0,
                       cb::barrier::none);
            c.msg_long(smsync::mon_addr(dcore, launch_mon, smsync::mon_reg::config), 0,
                       cb::barrier::none);
            c.msg_long(smsync::sob_addr(dcore, fire_sob), 0, cb::barrier::none);
            c.msg_long(smsync::sob_addr(dcore, launch_sob), 0, cb::barrier::none);
            hlthunk_session::cb_buffer cb;
            if (s.alloc_cb(cb, c.bytes().size())) {
                memcpy(cb.host, c.bytes().data(), c.bytes().size());
                const uint64_t seq = s.submit(cb, (uint32_t) c.bytes().size(), q1);
                if (seq == 0 || !s.wait(seq, wto)) {
                    printf("[SOBGATE WARN] disarm did not complete; a monitor may still be armed "
                           "(firing into an unmapped buffer resets the card)\n");
                }
                s.free_cb(cb);
            }
        }
        if (wedged) {
            // Do not unmap anything under a live CS (the h12 page-fault
            // signature). Leak these buffers; process exit reclaims them.
            printf("[SOBGATE WARN] wedged: leaving buffers mapped, no reset can be avoided\n");
            return;
        }
        if (fire_cb.host) {
            s.free_cb(fire_cb);
        }
        if (launch_cb.host) {
            s.free_cb(launch_cb);
        }
        if (inner_cb.host) {
            s.free_cb(inner_cb);
        }
    };

    if (!s.alloc_cb(fire_cb, 64) || !s.alloc_cb(launch_cb, 64)) {
        printf("[SOBGATE FAIL] out-buffer alloc\n");
        cleanup();
        return 1;
    }
    volatile uint32_t * fire_word   = (volatile uint32_t *) fire_cb.host;
    volatile uint32_t * launch_word = (volatile uint32_t *) launch_cb.host;
    *fire_word = 0;
    *launch_word = 0;

    // the launched program: one MsgLong that increments SOB_LAUNCH. Fetched
    // and executed by the CP_DMA below; the same SOB-increment write
    // sm_env_check uses for its active check.
    cb::builder inner;
    inner.msg_long(smsync::sob_addr(dcore, launch_sob), sm_objs::sob_obj_word(1, false, true),
                   cb::barrier::none);
    inner.align_to(64);
    const uint32_t inner_len = (uint32_t) inner.bytes().size();
    if (!s.alloc_cb(inner_cb, inner_len)) {
        printf("[SOBGATE FAIL] inner alloc\n");
        cleanup();
        return 1;
    }
    memcpy(inner_cb.host, inner.bytes().data(), inner_len);

    auto submit_sync = [&](cb::builder & b, uint32_t qid, const char * tag) -> bool {
        hlthunk_session::cb_buffer cb;
        if (!s.alloc_cb(cb, b.bytes().size())) {
            printf("[SOBGATE FAIL] %s alloc\n", tag);
            return false;
        }
        memcpy(cb.host, b.bytes().data(), b.bytes().size());
        const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), qid);
        const bool     ok  = seq != 0 && s.wait(seq, wto, nullptr);
        printf("[SOBGATE MARK] %s qid %u -> %s\n", tag, qid, ok ? "completed" : "TIMEOUT");
        s.free_cb(cb);
        return ok;
    };
    // reset both watch SOBs from q0: drop the long-SO bit, then a plain 0
    // (the two-word shape sm_env_check card-proves). q0 (not q1) so this is
    // ordered before the arms on the same queue: an arm that landed while a
    // previous stage's SOB was still 1 would fire the monitor immediately and
    // fake a launch
    auto reset_sobs = [&](const char * tag) -> bool {
        cb::builder b;
        for (uint32_t so : { fire_sob, launch_sob }) {
            b.msg_long(smsync::sob_addr(dcore, so), sm_objs::SOB_LONG_RESET, cb::barrier::none);
            b.msg_long(smsync::sob_addr(dcore, so), 0, cb::barrier::none);
        }
        return submit_sync(b, q0, tag);
    };
    // increment SOB_FIRE from q1 (never q0: the increment must not be ordered
    // behind the gate CB being measured)
    auto inc_fire = [&](const char * tag) -> bool {
        cb::builder b;
        b.msg_long(smsync::sob_addr(dcore, fire_sob), sm_objs::sob_obj_word(1, false, true),
                   cb::barrier::none);
        return submit_sync(b, q1, tag);
    };
    // one monitor: config, payload address hi/lo, payload data (no arm)
    auto mon_set = [&](cb::builder & b, uint32_t mon, uint64_t payload_va, uint32_t data) {
        smsync::monitor_desc md{};
        md.dcore        = dcore;
        md.mon_id       = mon;
        md.config       = sm_objs::mon_config_word(/*long_sob*/ false, /*cq_en*/ false,
                                                   /*wr_num_minus_1*/ 0, /*lbw_en*/ false);
        md.payload_addr = payload_va;
        md.payload_data = data;
        smsync::emit_monitor(b, md);
    };
    // arm a monitor for SOB_EQUAL == 1 (the absolute MsgLong form sm_env_check
    // reads back and card-proves). barrier none: the arm must not stall
    auto mon_arm = [&](cb::builder & b, uint32_t mon, uint32_t sob) {
        b.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::arm),
                   sm_objs::mon_arm_for_sob(sob, 1, /*equal*/ true), cb::barrier::none);
    };
    auto arm_pair = [&](const char * tag) -> bool {
        cb::builder b;
        mon_arm(b, fire_mon, fire_sob);
        mon_arm(b, launch_mon, launch_sob);
        b.align_to(64);
        return submit_sync(b, q0, tag);
    };
    auto poll_word = [](volatile uint32_t * w, uint32_t want, uint64_t timeout_us) -> uint64_t {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (*w == want) {
                return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - t0)
                    .count();
            }
            if ((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count() >= timeout_us) {
                return ~0ull;
            }
            usleep(50);
        }
    };

    // ---- monitor program: config, payload, arm ---------------------------------
    printf("[SOBGATE MARK] setup: monitor config + payload + arm begin\n");
    cb::builder setup;
    setup.msg_long(smsync::sob_addr(dcore, fire_sob), sm_objs::SOB_LONG_RESET, cb::barrier::none);
    setup.msg_long(smsync::sob_addr(dcore, fire_sob), 0, cb::barrier::none);
    setup.msg_long(smsync::sob_addr(dcore, launch_sob), sm_objs::SOB_LONG_RESET, cb::barrier::none);
    setup.msg_long(smsync::sob_addr(dcore, launch_sob), 0, cb::barrier::none);
    mon_set(setup, fire_mon, fire_cb.device_va, FIRE_MAGIC);
    mon_set(setup, launch_mon, launch_cb.device_va, LAUNCH_MAGIC);
    mon_arm(setup, fire_mon, fire_sob);
    mon_arm(setup, launch_mon, launch_sob);
    setup.align_to(64);
    {
        bringup_program prog;
        if (!wrap_program(setup, prog, "SOBGATE") ||
            !submit_program(s, prog, q0, "SOBGATE", /*cpdma*/ true)) {
            printf("[SOBGATE FAIL] monitor setup submit\n");
            cleanup();
            return 1;
        }
    }
    monitor_setup = true;
    printf("[SOBGATE MARK] setup: done\n");

    if (on_stub()) {
        // the stub journals packets but models neither QMAN nor SM
        const journal_api j = journal();
        const auto *      e = (j.get != nullptr && j.count != nullptr) ? j.get(j.count() - 1) : nullptr;
        const bool        ok = e != nullptr && count_op(e, PACKET_MSG_LONG) >= 10;
        printf("[SOBGATE %s] (stub: structure only)\n", ok ? "PASS" : "FAIL");
        cleanup();
        return ok ? 0 : 1;
    }

    int  rc             = 0;
    bool fire_ok        = false;
    bool launch_path_ok = false;

    // ---- stage BEFORE: arm -> increment -> launch (positive control) ----------
    printf("[SOBGATE MARK] stage=before begin\n");
    *fire_word   = 0;
    *launch_word = 0;
    if (!reset_sobs("before:reset")) {
        rc = 1;
    }
    if (!arm_pair("before:arm")) {
        rc = 1;
    }
    usleep(1000);  // let the arm writes post before the increment races them
    if (!inc_fire("before:increment")) {
        rc = 1;
    }
    const uint64_t fire_us = poll_word(fire_word, FIRE_MAGIC, 20000);
    fire_ok            = fire_us != ~0ull;
    printf("[SOBGATE MARK] before: monitor %s (word %08x)\n", fire_ok ? "FIRED" : "did NOT fire",
           *fire_word);
    {
        cb::builder b;
        b.cp_dma(inner_cb.device_va, inner_len);
        b.align_to(64);
        if (!submit_sync(b, q0, "before:launch")) {
            rc = 1;
        }
    }
    const uint64_t launch_us_before = poll_word(launch_word, LAUNCH_MAGIC, 20000);
    const bool     launched_before  = launch_us_before != ~0ull;
    launch_path_ok                  = launched_before;
    printf("[SOBGATE RESULT] stage=before monitor_fired=%d launch_ran=%d\n", fire_ok ? 1 : 0,
           launched_before ? 1 : 0);
    if (!launched_before) {
        rc = 1;
    }
    printf("[SOBGATE MARK] stage=before end\n");

    // ---- stage AFTER: one CB [arm][launch], then the increment -----------------
    struct after_res {
        bool launch_pre  = false;  // launch word landed while the SOB was still 0
        bool launch_ran  = false;
        bool monitor_fired = false;
        bool completed   = false;
    };
    auto run_after = [&](bool from_thread, after_res & r) {
        const char * tag = from_thread ? "after-thread" : "after-queue";
        printf("[SOBGATE MARK] stage=%s begin\n", tag);
        *fire_word   = 0;
        *launch_word = 0;
        if (!reset_sobs("after:reset")) {
            rc = 1;
        }
        // pre-arm in its own CB, then let it land: the gate CB re-arms below,
        // but a monitor whose arm write had not yet reached the SM would make
        // a missed launch indistinguishable from a stall
        if (!arm_pair("after:pre-arm")) {
            rc = 1;
        }
        usleep(1000);

        // ONE CB: the two arms, then THE launch packet
        cb::builder gate;
        mon_arm(gate, fire_mon, fire_sob);
        mon_arm(gate, launch_mon, launch_sob);
        gate.cp_dma(inner_cb.device_va, inner_len);
        gate.align_to(64);
        hlthunk_session::cb_buffer gcb;
        if (!s.alloc_cb(gcb, gate.bytes().size())) {
            printf("[SOBGATE FAIL] %s gate alloc\n", tag);
            rc = 1;
            return;
        }
        memcpy(gcb.host, gate.bytes().data(), gate.bytes().size());
        printf("[SOBGATE MARK] %s: submit arms+launch async on qid %u\n", tag, q0);
        const uint64_t seq = s.submit(gcb, (uint32_t) gate.bytes().size(), q0);
        if (seq == 0) {
            printf("[SOBGATE FAIL] %s: async submit failed\n", tag);
            s.free_cb(gcb);
            rc = 1;
            return;
        }

        // Sample with SOB_FIRE still 0 (the increment is not submitted until
        // after this poll). 2 ms is ~100x the 15-19 us launch term (h43).
        const uint64_t land_us = poll_word(launch_word, LAUNCH_MAGIC, 2000);
        r.launch_pre = (land_us != ~0ull);
        printf("[SOBGATE MARK] %s: pre-increment launch word %08x fire word %08x (%s)\n", tag,
               *launch_word, *fire_word, r.launch_pre ? "LANDED" : "not yet");

        if (from_thread) {
            std::thread th([&]() {
                usleep(3000);  // trail the launch: the increment is the gate's only release
                if (!inc_fire("after-thread:increment")) {
                    rc = 1;
                }
            });
            th.join();
        } else {
            if (!inc_fire("after-queue:increment")) {
                rc = 1;
            }
        }

        r.monitor_fired = poll_word(fire_word, FIRE_MAGIC, 20000) != ~0ull;
        r.completed     = s.wait(seq, wto, nullptr);
        r.launch_ran    = poll_word(launch_word, LAUNCH_MAGIC, 20000) != ~0ull;
        if (!r.completed) {
            wedged = true;  // a live CS must not be unmapped under
        }
        printf("[SOBGATE RESULT] stage=%s launch_pre_inc=%d launch_ran=%d monitor_fired=%d "
               "cb_completed=%d land_us=%s\n",
               tag, r.launch_pre ? 1 : 0, r.launch_ran ? 1 : 0, r.monitor_fired ? 1 : 0,
               r.completed ? 1 : 0, land_us == ~0ull ? ">2000" : "observed");
        s.free_cb(gcb);
        printf("[SOBGATE MARK] stage=%s end\n", tag);
    };

    after_res rq, rt;
    run_after(false, rq);
    if (wedged) {
        printf("[SOBGATE MARK] q0 wedged: skipping the host-thread arm\n");
    } else {
        run_after(true, rt);
    }

    if (wedged) {
        printf("[SOBGATE VERDICT] INCONCLUSIVE: the gate CB did not complete (wedge); no ordering "
               "conclusion can be drawn\n");
        rc = 1;
    } else if (!fire_ok) {
        printf("[SOBGATE VERDICT] INCONCLUSIVE: the monitor fire path was not proven "
               "(arm/payload), so the launch observation cannot be attributed\n");
        rc = 1;
    } else if (!launch_path_ok) {
        printf("[SOBGATE VERDICT] INCONCLUSIVE: the launch observable was not proven in stage "
               "BEFORE (CP_DMA -> SOB_LAUNCH -> monitor), so a missed launch in stage AFTER "
               "cannot be read as a stall\n");
        rc = 1;
    } else if (rq.launch_pre && rt.launch_pre) {
        printf("[SOBGATE VERDICT] NO CP-SIDE STALL: the launch dispatched with the monitor armed "
               "and the watch SOB still 0 (queue=%d thread=%d) -> S24's dependency half is dead\n",
               rq.launch_pre ? 1 : 0, rt.launch_pre ? 1 : 0);
    } else if (!rq.launch_pre && !rt.launch_pre) {
        printf("[SOBGATE VERDICT] POSSIBLE CP-SIDE STALL: the launch did not land until the "
               "increment in either arm -- a gate form may exist, investigate before closing S24\n");
    } else {
        printf("[SOBGATE VERDICT] INCONCLUSIVE: the two arms disagree (queue=%d thread=%d)\n",
               rq.launch_pre ? 1 : 0, rt.launch_pre ? 1 : 0);
        rc = 1;
    }

    cleanup();
    printf("[SOBGATE MARK] end rc=%d\n", rc);
    return rc;
}

// ⑥ sched-ARC DCCM probe: map sched ARC0's DCCM0 (the user-mappable block —
// the AUX regs with the queue PI/CI are not), watch the FW-info words
// (canary/asic_model/checkpoint_index/log_buf_ci — the latter two move if FW
// is alive), and dump the scheduler soft-queue area (sched_registers_t:
// common regs @0 + checkpoint[256] @0x10 + qs[0] @0x410) before/after
// pushing NOP envelopes. Bytes that appear and stay = the kernel push lands
// but production FW never consumes the DCCM queue (scal-ccb fallback);
// bytes that vanish = consumed.
int rung_arc_queue() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[ARCQ FAIL] no session\n");
        return 1;
    }

    // the hw-block ioctl is debug-mode-gated on this driver — enter first
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[ARCQ FAIL] SET_MODE\n");
        return 1;
    }

    // sched ARC0 DCCM0 (hl-thunk gaudi2_blocks.h @ pin; the AUX block with
    // the queue PI/CI regs is NOT user-mappable — only DCCM/ACP are)
    constexpr uint64_t ARC0_DCCM0_BASE = 0x1000007FFCE90000ull;
    constexpr size_t   Q_OFF           = 0x410;  // sched_registers_t.qs[0]

    uint32_t block_size = 0;
    uint64_t handle     = 0;
    if (hlthunk_get_hw_block(fd, ARC0_DCCM0_BASE, &block_size, &handle) != 0) {
        printf("[ARCQ FAIL] get_hw_block(DCCM0) rc\n");
        return 1;
    }
    printf("dccm block: size=0x%x handle=0x%llx\n", block_size, (unsigned long long) handle);
    void * dccm = mmap(nullptr, block_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
    if (dccm == MAP_FAILED) {
        printf("[ARCQ FAIL] mmap DCCM0\n");
        return 1;
    }
    const volatile uint32_t * regs = (const volatile uint32_t *) dccm;
    const volatile uint32_t * q    = (const volatile uint32_t *) ((uint8_t *) dccm + Q_OFF);

    auto dump_regs = [&](const char * tag) {
        printf("%s: canary=0x%08x asic_model=0x%08x checkpoint_idx=%u log_buf_ci=%u\n", tag, regs[0], regs[1],
               regs[2], regs[3]);
    };
    auto dump_q = [&](const char * tag) {
        printf("%s q@0x410:", tag);
        for (int i = 0; i < 8; i++) {
            printf(" %08x", q[i]);
        }
        printf("\n");
    };

    dump_regs("fw-info ");
    dump_q("before  ");
    usleep(1000000);
    dump_regs("1s later");  // checkpoint_idx / log_buf_ci movement = FW alive
    dump_q("idle    ");

    // push a NOP envelope (8 bytes: opcode 1, pad 0) x3 and watch the queue.
    // GAUDI_ARCQ_NOPUSH=1 is the control: same wall-clock, no push, so a canary
    // that still goes 0 -> 1 is the FW's own (slow) init, not our consumption.
    const bool push = !env_flag("GAUDI_ARCQ_NOPUSH");
    uint32_t nop_cmd[2] = { 1 /* SCHED_ARC_CMD_NOP */, 0 };
    for (int i = 0; i < (push ? 3 : 0); i++) {
        hl_debug_params_scheduler sched{};
        sched.cpu_id   = 0;
        sched.queue_id = 0;
        sched.buffer   = (uint64_t) (uintptr_t) &nop_cmd;
        sched.size     = sizeof(nop_cmd);
        hl_debug_args debug{};
        debug.op         = GAUDI_HL_DEBUG_OP_SCHED_SUBMIT_BUF;
        debug.input_ptr  = (uint64_t) (uintptr_t) &sched;
        debug.input_size = sizeof(sched);
        const int rc     = hlthunk_debug(fd, &debug);
        usleep(200000);
        printf("push %d: rc=%d", i, rc);
        for (int k = 0; k < 3; k++) {
            printf(" q[%d]=%08x", k, q[k]);
        }
        printf("\n");
    }
    usleep(1000000);
    dump_q("after 1s");
    dump_regs("final   ");

    munmap(dccm, block_size);
    gaudi_sched_arc_debug_mode_release(fd);
    printf("[ARCQ INFO] interpret: fw-info words moving = sched FW alive; NOP dwords "
           "(01000000 00000000) persisting at q[0..1] = kernel push lands but FW never consumes\n");
    return 0;  // informational: PASS/FAIL is the rung ladder's job
}


// ⓖ scal_stream — ladder steps (a) heartbeat + (b) NOP consumption of the
// scal-ccb transport (plan §H3c.3), one invocation per phase so a hang costs
// one driver reload. Everything except map/register failure is reported as
// INFO/WARN: the production FW's answers are the data we are here to collect.
int rung_scal_stream() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[SCAL FAIL] open\n");
        return 1;
    }

    std::string   err;
    scal_stream * ss = scal_stream::acquire(fd, &err);
    if (ss == nullptr) {
        printf("[SCAL FAIL] acquire: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    printf("[SCAL INFO] ring va=0x%llx core=0x%08x size=%u, ecb area core=0x%08x\n",
           (unsigned long long) ss->ring_dev_va(), ss->ring_core_addr(), ss->ring_size(),
           ss->ecb_area_core_addr());

    auto dump_regs = [&](const char * tag) {
        ss->refresh_fw();
        const scal_fw_state & f = ss->fw();
        printf("%s: canary=0x%08x hb=%u sched_type=%u so_set=%u assert=0x%x exc=0x%x ckpt=%u\n", tag,
               f.canary, f.heartbeat, f.sched_type, f.last_so_set_alloc_start_id, f.assert_code, f.exception_code,
               f.checkpoint_index);
    };
    auto dump_ccbs = [&](const char * tag) {
        ss->refresh_fw();
        printf("%s ccb:", tag);
        for (uint32_t i = 0; i < SCHED_ARC_MAX_STREAMS; i++) {
            if (ss->fw().ccb_size[i] != 0) {
                printf(" [%u]=0x%08x/%u", i, ss->fw().ccb_addr[i], ss->fw().ccb_size[i]);
            }
        }
        printf("\n");
    };

    // (a) aliveness: a free-running heartbeat that does not move means these
    // DCCM offsets do not hold the production scheduler registers
    dump_regs("a. snapshot");
    dump_ccbs("a. snapshot");
    if (on_stub()) {
        // the stub's scheduler only runs inside ggml_gaudi_stub_scal_step()
        printf("[SCAL INFO] (a) heartbeat idle (stub FW runs only when stepped)\n");
    } else {
        const bool alive = ss->fw_alive(500);
        printf("[SCAL %s] (a) heartbeat %s\n", alive ? "INFO" : "WARN", alive ? "moving" : "FROZEN");
    }

    // (b) register a fresh 64 KB ring in ccb[31] and ring one NOP through the
    // PI doorbell; on the stub the Tier-3 scheduler then consumes it
    if (!ss->register_ring(CCB_DEFAULT_STREAM_ID, &err)) {
        printf("[SCAL FAIL] (b) register_ring: %s\n", err.c_str());
        scal_stream::release(fd);
        hlthunk_close(fd);
        return 1;
    }
    dump_regs("b. after-reg");
    dump_ccbs("b. after-reg");

    const uint32_t nop_pkt[1] = { sched_nop_word(0) };
    if (!ss->submit_packet(nop_pkt, sizeof(nop_pkt), &err)) {
        printf("[SCAL FAIL] (b) submit NOP: %s\n", err.c_str());
        scal_stream::release(fd);
        hlthunk_close(fd);
        return 1;
    }
    printf("[SCAL INFO] (b) PI %u rung on stream %u\n", ss->pi(), ss->stream_id());

    bool consumed_ok = true;
    if (on_stub()) {
        // the stub's scheduler runs only when asked: step it here
        void * h    = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
        auto   step = h != nullptr ? (uint32_t (*)(int)) dlsym(h, "ggml_gaudi_stub_scal_step") : nullptr;
        auto   ci   = h != nullptr ? (uint32_t (*)(int, uint32_t)) dlsym(h, "ggml_gaudi_stub_scal_ci") : nullptr;
        if (step == nullptr) {
            printf("[SCAL FAIL] (b) stub has no scal emulator\n");
            consumed_ok = false;
        } else {
            const uint32_t consumed = step(fd);
            const uint32_t at       = ci != nullptr ? ci(fd, ss->stream_id()) : 0;
            consumed_ok             = consumed == 1;
            printf("[SCAL %s] (b) scheduler consumed %u command(s), ci=%u (expected 1, ci=%u)\n",
                   consumed_ok ? "PASS" : "FAIL", consumed, at, ss->pi());
        }
    } else {
        usleep(200 * 1000);  // give the FW time to pick the ring up
    }

    dump_regs("b. after-nop");
    dump_ccbs("b. after-nop");
    if (g_dump) {
        dump_cb("ring head", ss->ring(), 64);
    }

    scal_stream::release(fd);
    hlthunk_close(fd);
    printf("[SCAL INFO] triage: FROZEN hb -> wrong FW/offsets (check sched_type); PI accepted but no movement "
           "-> PI units or the canary (GAUDI_SCAL_CANARY=1); assert/exception -> recipe base or group/cpu\n");
    return consumed_ok ? 0 : 1;
}

// ⓙ eml_probe — can the host reach the per-tensor EML descriptor window?
// §6 pins the descriptors at DCORE0_TPC0_EML_TPC_CFG_KERNEL_TENSOR_<0..15>
// = 0x1000_0007_FF80_4100 + n*0x50. Both launch paths need a write path into
// that window; this probes it with a bare LIN_DMA (no fence — the QMAN fence
// counters are uninitialised on a fresh device) and reads it back.
int rung_eml_probe() {
    // mmDCORE0_TPC0_EML_TPC_CFG_KERNEL_TENSOR_0_BASE (gaudi2_blocks.h:69);
    // notes §6 had a typo (0x10000007FF804100), which routes as host memory.
    // The window is a REGISTER block: PDMA writes are RAZWI
    // ("PSOC HBW AW RAZWI ... address 0x1000007FF8041000"), so the only write
    // path is a QMAN register write. The readback lives in the driver's
    // debugfs (`addr` + `data32`), which can read cfg regions.
    const uint64_t eml_base = 0x1000007FF8041000ull;
    const uint32_t span     = 0x50;  // one TensorDesc2

    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[EML FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[EML FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);

    const char * dma_env = getenv("GAUDI_EML_DMA");
    if (dma_env != nullptr && dma_env[0] != '\0' && strcmp(dma_env, "0") != 0) {
        // the dead end, kept for the record: a bare LIN_DMA to the register
        // window retires (status 0) but the write is ignored and the PDMA
        // raises "HBW write returned with error BRESP" -> device reset
        void * stage = nullptr;
        if (posix_memalign(&stage, 4096, span) != 0 || stage == nullptr) {
            hlthunk_close(fd);
            return 1;
        }
        memset(stage, 0x5A, span);
        const uint64_t map = hlthunk_host_memory_map(fd, stage, 0, span);
        if (map == 0) {
            free(stage);
            hlthunk_close(fd);
            return 1;
        }
        cb::builder c;
        c.lin_dma(map, eml_base, span, cb::barrier::none);
        hlthunk_session::cb_buffer ccb;
        bool ok = s.alloc_cb(ccb, c.bytes().size());
        if (ok) {
            memcpy(ccb.host, c.bytes().data(), c.bytes().size());
            const uint64_t seq = s.submit(ccb, (uint32_t) c.bytes().size(), s.copy_qid());
            uint32_t       st  = 0;
            ok = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
            printf("[EML %s] LIN_DMA probe (seq %llu, status %u)\n", ok ? "PASS" : "FAIL",
                   (unsigned long long) seq, st);
            s.free_cb(ccb);
        }
        hlthunk_memory_unmap(fd, map);
        free(stage);
        hlthunk_close(fd);
        return ok ? 0 : 1;
    }

    // QMAN register-write path: WRegBulk into the engine-cfg window at the
    // offset the EML block maps to (default 0x1000 = TENSOR_0 when the window
    // base is EML_CFG_BASE 0x1000007FF8040000; GAUDI_EML_OFF overrides).
    // block_tpc starts with kernel_tensor_0 at offset 0 (tpc_regs.h:1192), and
    // gaudi2_blocks.h puts TENSOR_0 at EML_TPC_CFG_BASE 0x...41000 — so the
    // QMAN engine-cfg window is based there and the descriptor offset is 0x0
    uint32_t off = 0x0;
    if (const char * v = getenv("GAUDI_EML_OFF"); v != nullptr && v[0] != '\0') {
        off = (uint32_t) strtoul(v, nullptr, 0);
    }
    uint32_t vals[20];
    for (uint32_t i = 0; i < 20; i++) {
        vals[i] = 0x5A5A0000u + 4 * i;
    }

    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[EML FAIL] hw_ip\n");
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t sram_va = hw.sram_base_address + 0x10000;

    cb::builder p;
    p.wreg_bulk(off, vals, 20, cb::barrier::none);
    p.align_to(64);
    const uint32_t cb_size = (uint32_t) p.bytes().size();

    void * stage = nullptr;
    if (posix_memalign(&stage, 4096, cb_size) != 0 || stage == nullptr) {
        printf("[EML FAIL] staging alloc\n");
        hlthunk_close(fd);
        return 1;
    }
    memset(stage, 0, cb_size);
    memcpy(stage, p.bytes().data(), cb_size);
    const uint64_t src_va = hlthunk_host_memory_map(fd, stage, 0, cb_size);
    if (src_va == 0) {
        printf("[EML FAIL] host map\n");
        free(stage);
        hlthunk_close(fd);
        return 1;
    }
    cb::builder c;
    c.lin_dma(src_va, sram_va, cb_size, cb::barrier::none);
    hlthunk_session::cb_buffer ccb;
    bool ok = s.alloc_cb(ccb, c.bytes().size());
    if (ok) {
        memcpy(ccb.host, c.bytes().data(), c.bytes().size());
        const uint64_t seq = s.submit(ccb, (uint32_t) c.bytes().size(), s.copy_qid());
        uint32_t       st  = 0;
        ok = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
        printf("[EML %s] stage CB -> SRAM 0x%llx (seq %llu, status %u)\n", ok ? "PASS" : "FAIL",
               (unsigned long long) sram_va, (unsigned long long) seq, st);
        s.free_cb(ccb);
    }
    hlthunk_memory_unmap(fd, src_va);
    free(stage);

    uint64_t seq = 0;
    if (ok) {
        seq = s.submit_at(sram_va, cb_size, g_qid_override ? g_qid_override : 20u);
        uint32_t st = 0;
        ok = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
        printf("[EML %s] WRegBulk offset 0x%x on qid %u (seq %llu, status %u)\n",
               ok ? "PASS" : "FAIL", off, g_qid_override ? g_qid_override : 20u,
               (unsigned long long) seq, st);
    }
    printf("[EML INFO] expected at 0x%llx: %08x %08x %08x %08x (read it with debugfs "
           "`addr`/`data32`)\n",
           (unsigned long long) eml_base, vals[0], vals[1], vals[2], vals[3]);
    hlthunk_close(fd);
    return ok ? 0 : 1;
}

// ⓘ sram_cb — the §23 launch form: a command buffer that lives in *device*
// memory (SRAM), submitted by its device VA with no USER_ALLOC_CB flag. The
// HCK test core launches TPC kernels exactly this way on a fresh driver (no FW,
// no QMAN reset), and it completes where host-mapped user CBs hang. This rung
// stages a 64-byte NOP CB with one bare LIN_DMA (no fence: the QMAN fence
// counters are not initialised yet) and submits it on a TPC queue.
int rung_sram_cb() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[SRAM FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[SRAM FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);

    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0 || hw.sram_size == 0) {
        printf("[SRAM FAIL] hw_ip: no user SRAM\n");
        hlthunk_close(fd);
        return 1;
    }
    const uint32_t qid = g_qid_override ? g_qid_override : 20u;  // dcore0/TPC0
    printf("[SRAM INFO] sram base 0x%llx size 0x%x, qid %u\n",
           (unsigned long long) hw.sram_base_address, hw.sram_size, qid);

    cb::builder b;
    b.nop();
    b.align_to(64);
    const uint32_t cb_size = (uint32_t) b.bytes().size();
    const uint64_t sram_va = hw.sram_base_address + 0x10000;  // scratch past the base

    void * stage = nullptr;
    if (posix_memalign(&stage, 4096, cb_size) != 0 || stage == nullptr) {
        printf("[SRAM FAIL] staging alloc\n");
        hlthunk_close(fd);
        return 1;
    }
    memset(stage, 0, cb_size);
    memcpy(stage, b.bytes().data(), cb_size);

    const uint64_t src_va = hlthunk_host_memory_map(fd, stage, 0, cb_size);
    if (src_va == 0) {
        printf("[SRAM FAIL] host map\n");
        free(stage);
        hlthunk_close(fd);
        return 1;
    }

    // bare LIN_DMA, no fence (scal's copies carry one only after FW config)
    cb::builder                        c;
    c.lin_dma(src_va, sram_va, cb_size, cb::barrier::none);
    hlthunk_session::cb_buffer         ccb;
    if (!s.alloc_cb(ccb, c.bytes().size())) {
        printf("[SRAM FAIL] copy cb alloc\n");
        hlthunk_memory_unmap(fd, src_va);
        free(stage);
        hlthunk_close(fd);
        return 1;
    }
    memcpy(ccb.host, c.bytes().data(), c.bytes().size());
    uint64_t seq    = s.submit(ccb, (uint32_t) c.bytes().size(), s.copy_qid());
    uint32_t status = 0;
    bool     ok     = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &status);
    printf("[SRAM %s] stage copy qid %u -> SRAM 0x%llx (seq %llu, status %u)\n", ok ? "PASS" : "FAIL",
           s.copy_qid(), (unsigned long long) sram_va, (unsigned long long) seq, status);
    s.free_cb(ccb);
    hlthunk_memory_unmap(fd, src_va);
    free(stage);

    if (!ok) {
        hlthunk_close(fd);
        return 1;
    }

    // the launch form under test: the chunk names the SRAM CB, flags 0
    seq    = s.submit_at(sram_va, cb_size, qid);
    status = 0;
    ok     = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &status);
    printf("[SRAM %s] TPC qid %u SRAM CB (seq %llu, status %u)\n", ok ? "PASS" : "FAIL", qid,
           (unsigned long long) seq, status);
    hlthunk_close(fd);
    return ok ? 0 : 1;
}

// ⓚ tpc_launch — the descriptor launch path, on our own data.
//
// §24 established that the captured per-TPC program's WRegBulk is a
// Gaudi2TpcDesc written at qm_tensor_0 (0xB5DC): 16 tensor records + sync
// object + non-tensor descriptor. This rung rebuilds exactly that stream
// (gaudi-tpc-desc.h) for a real tpc-clang kernel and verifies the result on
// silicon: kernel .text + operands staged in SRAM, descriptors pointing at
// them, execute pushed through the QMAN engine-cfg window.
//
//   GAUDI_TPC_TEXT    path to the tpc-clang ELF (required)
//   GAUDI_TPC_N       element count (default 4096)
//   GAUDI_TPC_PULSES  0xB0E0 pulses from the capture (default 0: not needed)
//   GAUDI_TPC_SO      0 = zero the descriptor sync object (default: SOB add 1)
//   GAUDI_TPC_SLEEP   ms to wait for the TPC after the CB completes (default 100)

static bool sram_write(int fd, hlthunk_session & s, uint64_t dst, const void * src, size_t bytes,
                       const char * tag) {
    const size_t alloc = (bytes + 63) & ~(size_t) 63;
    void *       stage = nullptr;
    if (posix_memalign(&stage, 4096, alloc) != 0 || stage == nullptr) {
        return false;
    }
    memset(stage, 0, alloc);
    memcpy(stage, src, bytes);
    const uint64_t map = hlthunk_host_memory_map(fd, stage, 0, bytes);
    if (map == 0) {
        free(stage);
        return false;
    }
    cb::builder                c;
    hlthunk_session::cb_buffer ccb;
    bool                       ok = s.alloc_cb(ccb, 24);
    if (ok) {
        c.lin_dma(map, dst, (uint32_t) bytes, cb::barrier::none);
        memcpy(ccb.host, c.bytes().data(), c.bytes().size());
        const uint64_t seq = s.submit(ccb, (uint32_t) c.bytes().size(), s.copy_qid());
        uint32_t       st  = 0;
        ok = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
        printf("[TPC %s] stage %zu B -> 0x%llx (seq %llu, status %u)\n", ok ? "PASS" : "FAIL", bytes,
               (unsigned long long) dst, (unsigned long long) seq, st);
        s.free_cb(ccb);
    }
    hlthunk_memory_unmap(fd, map);
    free(stage);
    (void) tag;
    return ok;
}

static bool sram_read(int fd, hlthunk_session & s, uint64_t src, void * dst, size_t bytes) {
    const size_t alloc = (bytes + 63) & ~(size_t) 63;
    void *       stage = nullptr;
    if (posix_memalign(&stage, 4096, alloc) != 0 || stage == nullptr) {
        return false;
    }
    memset(stage, 0, alloc);
    const uint64_t map = hlthunk_host_memory_map(fd, stage, 0, bytes);
    if (map == 0) {
        free(stage);
        return false;
    }
    cb::builder                c;
    hlthunk_session::cb_buffer ccb;
    bool                       ok = s.alloc_cb(ccb, 24);
    if (ok) {
        c.lin_dma(src, map, (uint32_t) bytes, cb::barrier::none);
        memcpy(ccb.host, c.bytes().data(), c.bytes().size());
        const uint64_t seq = s.submit(ccb, (uint32_t) c.bytes().size(), s.copy_qid());
        uint32_t       st  = 0;
        ok = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
        if (ok) {
            memcpy(dst, stage, bytes);
        }
        s.free_cb(ccb);
    }
    hlthunk_memory_unmap(fd, map);
    free(stage);
    return ok;
}

// the card needs ~30-60 s to recover from a faulting submission; retry the
// open instead of failing the rung on the previous run's recovery window
static int open_device_retry(uint32_t secs = 90) {
    for (uint32_t i = 0; i < secs; i++) {
        const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
        if (fd >= 0) {
            if (i != 0) {
                printf("[TPC INFO] device open after %us\n", i);
            }
            return fd;
        }
        if (i == 0) {
            printf("[TPC INFO] device busy (recovery?), retrying up to %us\n", secs);
        }
        sleep(1);
    }
    return -1;
}

int rung_tpc_launch() {
    // kernel ELF: explicit env first, then the build tree (compile-time path),
    // then the layout the device container mounts (build_gaudi/kernels)
    char def_path[512];
    snprintf(def_path, sizeof(def_path), "%s/add_f32_gaudi2.o", GAUDI_KERNEL_ELF_DIR);
    const char * path = getenv("GAUDI_TPC_TEXT");
    if (path == nullptr || path[0] == '\0') {
        path = access(def_path, R_OK) == 0 ? def_path : "kernels/add_f32_gaudi2.o";
    }
    if (path == nullptr || path[0] == '\0') {
        printf("[TPC FAIL] GAUDI_TPC_TEXT=<tpc-clang ELF> is required\n");
        return 1;
    }
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        printf("[TPC FAIL] cannot open %s\n", path);
        return 1;
    }
    std::vector<uint8_t> elf;
    {
        uint8_t chunk[4096];
        size_t  n;
        while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
            elf.insert(elf.end(), chunk, chunk + n);
        }
        fclose(f);
    }
    tpc_elf     tpc;
    std::string err;
    if (!load_tpc_elf(elf.data(), elf.size(), tpc, err)) {
        printf("[TPC FAIL] %s: %s\n", path, err.c_str());
        return 1;
    }
    printf("[TPC INFO] kernel %s .text %u B\n", tpc.kernel_name.c_str(), tpc.tpc_binary_size);
    {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < tpc.tpc_binary_size; i++) {
            h = (h ^ tpc.tpc_binary[i]) * 1099511628211ull;
        }
        printf("[TPC INFO] .text hash 0x%016llx path %s\n", (unsigned long long) h, path);
    }

    uint32_t n = 4096;
    if (const char * v = getenv("GAUDI_TPC_N"); v != nullptr && v[0] != '\0') {
        n = (uint32_t) strtoul(v, nullptr, 0);
    }
    if (n == 0 || n > (1u << 22)) {
        printf("[TPC FAIL] bad GAUDI_TPC_N %u\n", n);
        return 1;
    }
    const uint32_t items = (n + 63) / 64;

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[TPC FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[TPC FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);

    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[TPC FAIL] hw_ip\n");
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t sram = hw.sram_base_address;
    printf("[TPC INFO] sram base 0x%llx size 0x%x, N=%u items=%u\n", (unsigned long long) sram,
           hw.sram_size, n, items);

    // Two memory models:
    //   GAUDI_TPC_DRAM=1 — kernel .text and operands in device DRAM (what the
    //                      backend does: ggml buffers are device_memory_alloc'd)
    //   default          — everything in SRAM (the test core's layout)
    const bool dram = getenv("GAUDI_TPC_DRAM") != nullptr && atoi(getenv("GAUDI_TPC_DRAM")) != 0;
    uint64_t   k_va = 0, a_va = 0, b_va = 0, o_va = 0, cb_va = 0, sram_cb = 0;
    std::vector<uint64_t> handles;  // leaked with the process (bring-up rung)
    if (dram) {
        const uint64_t sizes[4] = { tpc.tpc_binary_size, (uint64_t) n * 4, (uint64_t) n * 4,
                                    (uint64_t) n * 4 };
        uint64_t *     vas[4]   = { &k_va, &a_va, &b_va, &o_va };
        for (int i = 0; i < 4; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            const uint64_t v = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (v == 0) {
                printf("[TPC FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
            handles.push_back(h);
            *vas[i] = v;
        }
        cb_va = sram + 0x100000;  // the CB stays in SRAM (engine-visible, tiny)
        printf("[TPC INFO] DRAM: kernel 0x%llx a 0x%llx b 0x%llx out 0x%llx\n",
               (unsigned long long) k_va, (unsigned long long) a_va, (unsigned long long) b_va,
               (unsigned long long) o_va);
    } else {
        // SRAM layout: kernel .text, the two inputs, the output, then the CB.
        // Offsets scale with N — fixed 64 KB slots silently overlap above 16384.
        const uint64_t slot   = ((uint64_t) n * sizeof(float) + 0xFFFF) & ~(uint64_t) 0xFFFF;
        const uint64_t k_off  = 0x00000;
        const uint64_t a_off  = (k_off + tpc.tpc_binary_size + 0xFFFF) & ~(uint64_t) 0xFFFF;
        const uint64_t b_off  = a_off + slot;
        const uint64_t o_off  = b_off + slot;
        const uint64_t cb_off = o_off + slot;
        if (cb_off + 0x10000 > hw.sram_size) {
            printf("[TPC FAIL] N=%u does not fit SRAM (need 0x%llx, have 0x%x)\n", n,
                   (unsigned long long) (cb_off + 0x10000), hw.sram_size);
            hlthunk_close(fd);
            return 1;
        }
        k_va = sram + k_off;
        a_va = sram + a_off;
        b_va = sram + b_off;
        o_va = sram + o_off;
        cb_va = sram + cb_off;
    }
    sram_cb = cb_va;

    std::vector<float> a(n), b(n), out(n);
    for (uint32_t i = 0; i < n; i++) {
        a[i]   = 1.5f;
        b[i]   = 2.25f;
        out[i] = -1.0f;
    }

    tpc::desc d               = {};
    d.tensors[0]              = tpc::make_tensor_1d(a_va, n, 4);
    d.tensors[1]              = tpc::make_tensor_1d(b_va, n, 4);
    d.tensors[2]              = tpc::make_tensor_1d(o_va, n, 4);
    d.so.message              = 0x80000001u;  // SOB add 1
    d.so.addr                 = 0xFC1006D8u;  // dcore0 OBJS SOB (the capture's)
    d.k.kernel_base_lo        = (uint32_t) (k_va & 0xFFFFFFFFu);
    d.k.kernel_base_hi        = (uint32_t) (k_va >> 32);
    d.k.tid[0][0]             = 0;      // base
    d.k.tid[0][1]             = items;  // size: ceil(N/64) work items
    d.k.kernel_config         = tpc::default_kernel_config(0);
    d.k.kernel_id             = 0;
    if (const char * v = getenv("GAUDI_TPC_SO"); v != nullptr && v[0] == '0') {
        d.so.message = 0;
        d.so.addr    = 0;
    }
    // field overrides for A/B runs against the captured reference
    if (const char * v = getenv("GAUDI_TPC_KCFG"); v != nullptr && v[0] != '\0') {
        d.k.kernel_config = (uint32_t) strtoul(v, nullptr, 0);
    }
    if (const char * v = getenv("GAUDI_TPC_KID"); v != nullptr && v[0] != '\0') {
        d.k.kernel_id = (uint32_t) strtoul(v, nullptr, 0);
    }
    if (const char * v = getenv("GAUDI_TPC_TID"); v != nullptr && v[0] != '\0') {
        // "<b0,b1,b2,b3,b4>:<s0,s1,s2,s3,s4>"
        unsigned b[5], s[5];
        if (sscanf(v, "%u,%u,%u,%u,%u:%u,%u,%u,%u,%u", &b[0], &b[1], &b[2], &b[3], &b[4], &s[0],
                   &s[1], &s[2], &s[3], &s[4]) == 10) {
            for (int k = 0; k < 5; k++) {
                d.k.tid[k][0] = b[k];
                d.k.tid[k][1] = s[k];
            }
        } else {
            printf("[TPC FAIL] bad GAUDI_TPC_TID '%s'\n", v);
        }
    }
    uint64_t lut[4]  = {0, 0, 0, 0};
    bool     use_lut = false;
    if (const char * v = getenv("GAUDI_TPC_LUT"); v != nullptr && v[0] == '1') {
        // the reference points them at four SRAM buffers; mirror that with the
        // kernel image tail and the three operands
        lut[0]   = k_va + tpc.tpc_binary_size;
        lut[1]   = a_va;
        lut[2]   = b_va;
        lut[3]   = o_va;
        use_lut  = true;
    }

    // 0xB0E0 pulses: the capture writes 19 of them, but they are not needed for
    // execution (card A/B 2026-10-26: 0 pulses, same result)
    uint32_t pulses = 0;
    if (const char * v = getenv("GAUDI_TPC_PULSES"); v != nullptr && v[0] != '\0') {
        pulses = (uint32_t) strtoul(v, nullptr, 0);
    }
    uint32_t sleep_ms = 100;
    if (const char * v = getenv("GAUDI_TPC_SLEEP"); v != nullptr && v[0] != '\0') {
        sleep_ms = (uint32_t) strtoul(v, nullptr, 0);
    }

    // engine barrier on execute = the QMAN waits for the TPC before the CS retires
    const bool exec_eb = getenv("GAUDI_TPC_EB") == nullptr || atoi(getenv("GAUDI_TPC_EB")) != 0;

    cb::builder p;
    tpc::build_program(p, d, k_va, use_lut ? lut : nullptr, pulses, exec_eb);
    p.align_to(64);
    const uint32_t cb_size = (uint32_t) p.bytes().size();
    if (g_dump) {
        dump_cb("tpc_launch", p.bytes().data(), cb_size);
    }

    // sram_write is a plain LIN_DMA copy: it works for any device VA (SRAM or
    // DRAM), so DRAM staging reuses it unchanged
    bool ok = sram_write(fd, s, k_va, tpc.tpc_binary, tpc.tpc_binary_size, "kernel") &&
              sram_write(fd, s, a_va, a.data(), a.size() * sizeof(float), "a") &&
              sram_write(fd, s, b_va, b.data(), b.size() * sizeof(float), "b") &&
              sram_write(fd, s, o_va, out.data(), out.size() * sizeof(float), "out") &&
              sram_write(fd, s, sram_cb, p.bytes().data(), cb_size, "cb");
    if (!ok) {
        printf("[TPC FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    if (const char * aa = getenv("GAUDI_TPC_ALLOC_AFTER"); aa != nullptr && aa[0] != '\0') {
        // does N completed LIN_DMA CS break the device allocator? (the backend's
        // first non-launch allocation after ~15 H2D/D2H copies fails)
        const uint32_t n_copies = (uint32_t) strtoul(aa, nullptr, 0);
        uint8_t        scratch[64] = {0};
        for (uint32_t i = 0; i < n_copies; i++) {
            sram_write(fd, s, sram + 0x200000, scratch, sizeof(scratch), "probe");
        }
        const uint64_t h = hlthunk_device_memory_alloc(fd, 896, 0, true, false);
        printf("[TPC INFO] alloc after %u copies: handle=0x%llx%c", n_copies, (unsigned long long) h, 10);
    }

    const uint32_t qid = g_qid_override ? g_qid_override : 20u;  // dcore0/TPC0
    const uint64_t seq = s.submit_at(sram_cb, cb_size, qid);
    uint32_t       st  = 0;
    ok = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
    printf("[TPC %s] launch qid %u (seq %llu, status %u, %u pulses)\n", ok ? "PASS" : "FAIL", qid,
           (unsigned long long) seq, st, pulses);
    if (!ok) {
        hlthunk_close(fd);
        return 1;
    }

    usleep((useconds_t) sleep_ms * 1000);
    std::vector<float> got(n, 0.0f);
    if (!sram_read(fd, s, o_va, got.data(), got.size() * sizeof(float))) {
        printf("[TPC FAIL] readback\n");
        hlthunk_close(fd);
        return 1;
    }

    uint32_t bad = 0;  // done inline: this rung is card-only bring-up
    for (uint32_t i = 0; i < n; i++) {
        if (got[i] != 3.75f) {
            if (bad < 4) {
                printf("[TPC INFO] out[%u] = %.6f (want 3.75)\n", i, got[i]);
            }
            bad++;
        }
    }
    printf("[TPC %s] add_f32 %u elements: %u mismatches\n", bad == 0 ? "PASS" : "FAIL", n, bad);
    hlthunk_close(fd);
    return bad == 0 ? 0 : 1;
}

// ⓛ gemv_probe — the GEMV descriptor/index-space fast loop (notes §27
// A/B).
//
// The backend's MUL_MAT GEMV launch form with deterministic data and no
// test-backend-ops tensor packing in the way: DRAM tensors, x = 1, w[k,row] =
// row, so the CPU reference is out[row] = K*row (integer-exact in f32). One
// (K, N, kernel) per invocation. Run k=4096 last — a fault costs ~40 s of
// device recovery.
//
//   GAUDI_GEMV_K       K (default 256)
//   GAUDI_GEMV_N       N output rows (default 16; N=1 then N=4 is the H1
//                      dim-1-descriptor test)
//   GAUDI_GEMV_KERNEL  kernel basename (default gemv_f32; H2/H3 probes:
//                      gemv_row stores the row index, gemv_kdim stores
//                      get_dim_size(weight, 0))
//   GAUDI_GEMV_SLEEP   ms to sleep after the CS (default 100)

static uint32_t gemv_env_u32(const char * name, uint32_t def) {
    if (const char * v = getenv(name); v != nullptr && v[0] != '\0') {
        return (uint32_t) strtoul(v, nullptr, 0);
    }
    return def;
}

// ⓜ s11_order — S11 ordering probe (h4-next-plan §2): does a CS carry more
// than one chunk, and does the execute packet's engine barrier hold the chunk
// that follows it on the same queue?
//
// The first question is the one that resets the card today: a two-chunk CS of
// (wait, add) never retired and the TPC's completion write came back with
// `tpc_lbw_bresp_err` (RAZWI at the sync-manager CFG base, i.e. the SOB write
// found no object). The launcher runs six chunks per CS, so the probe's chunk
// form is the suspect: it hand-set the sync object and never reset it, while
// the launcher emits a QMAN SOB `set` at the top of every chunk and takes SO
// slots from gaudi_so_addr(). This rung rebuilds the chunks in either form and
// stays one variant per process — a fault costs a device reset.
//
//   GAUDI_S11_CHUNKS  comma list of `add` | `wait` | `chain` (default
//                     "add,add"); `chain` adds the previous add's output to
//                     b, so an ordering violation shows up as 1.25 instead of
//                     6.0
//   GAUDI_S11_QIDS    comma qids: one applies to every chunk, else one per
//                     chunk (default 20,24)
//   GAUDI_S11_SO      slots (default) | shared | none
//   GAUDI_S11_RESET   1 (default) = launcher form: QMAN SOB set at the top of
//                     every chunk; 0 = the old raw probe form
//   GAUDI_S11_POLL    the wait chunk's poll address: `other` (default, the SOB
//                     of the nearest add chunk), `self`, or an explicit hex
//                     address
//   GAUDI_S11_TARGET  value the wait chunk polls for (default 1)
//   GAUDI_S11_ROUNDS  repeat the CS N times (default 1)
//   GAUDI_S11_N       elements per add operand (default 4096)
//   GAUDI_S11_SLEEP   ms after the CS before readback (default 50)
//   GAUDI_S11_CB_HIGH 1 = put the CBs after the data buffers (the first probe
//                     layout, which faults); default = sram + 0x1000, the
//                     launcher's CB area
//   GAUDI_S11_TEXT / GAUDI_S11_WAIT_TEXT  kernel ELF overrides
//
// Reading the result:
//   add,add                     both outputs 3.75 -> a two-chunk CS retires.
//   wait,add on ONE qid, poll=other
//     fast (ms) + add correct   -> chunks are NOT held: the add ran while the
//                                  wait chunk spun (the barrier does not order
//                                  chunks -> every kernel needs a prologue).
//     slow (seconds)            -> the barrier DOES hold the next chunk (S11
//                                  can use one wait chunk per queue).
static std::vector<std::string> s11_split(const char * v, char sep) {
    std::vector<std::string> out;
    if (v == nullptr) {
        return out;
    }
    std::string cur;
    for (const char * p = v; *p != '\0'; p++) {
        if (*p == sep) {
            if (!cur.empty()) {
                out.push_back(cur);
            }
            cur.clear();
        } else {
            cur.push_back(*p);
        }
    }
    if (!cur.empty()) {
        out.push_back(cur);
    }
    return out;
}

// load_tpc_elf does NOT copy the ELF ("elf is not copied"), so tpc_binary is a
// view into the caller's buffer: it must outlive the tpc_elf. A local vector
// here would leave tpc_binary dangling and the rung would stage 896 bytes of
// freed heap as kernel text (card signature: `tpc_illegal_instruction`, while
// the CB bytes and a hash taken inside this function both look correct).
static bool s11_load_elf(const char * path, std::vector<uint8_t> & elf_store, tpc_elf & out) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        printf("[S11 FAIL] cannot open %s\n", path);
        return false;
    }
    elf_store.clear();
    uint8_t chunk[4096];
    size_t  n;
    while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
        elf_store.insert(elf_store.end(), chunk, chunk + n);
    }
    fclose(f);
    std::string err;
    if (!load_tpc_elf(elf_store.data(), elf_store.size(), out, err)) {
        printf("[S11 FAIL] %s: %s\n", path, err.c_str());
        return false;
    }
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < out.tpc_binary_size; i++) {
        h = (h ^ out.tpc_binary[i]) * 1099511628211ull;
    }
    printf("[S11 INFO] kernel %s .text %u B hash 0x%016llx path %s\n", out.kernel_name.c_str(),
           out.tpc_binary_size, (unsigned long long) h, path);
    return true;
}

static void s11_kernel_path(const char * env, const char * name, char * out, size_t cap) {
    const char * v = getenv(env);
    if (v != nullptr && v[0] != '\0') {
        snprintf(out, cap, "%s", v);
        return;
    }
    char def[512];
    snprintf(def, sizeof(def), "%s/%s", GAUDI_KERNEL_ELF_DIR, name);
    if (access(def, R_OK) == 0) {
        snprintf(out, cap, "%s", def);
    } else {
        // the device container mounts build_gaudi at the cwd's parent layout:
        // kernels/ sits beside the binaries (the tpc_launch convention)
        snprintf(out, cap, "kernels/%s", name);
    }
}

int rung_s11_order() {
    // GAUDI_S11_CALL_TPC=1 runs the known-good rung from this rung's process
    // and env, to separate "this code" from "this environment" when both build
    // the same chunk.
    if (gemv_env_u32("GAUDI_S11_CALL_TPC", 0) != 0) {
        return rung_tpc_launch();
    }
    // PRINT builds the chunk programs and dumps them without a device, so the
    // bytes can be diffed against a known-good rung (tpc_launch --dump).
    const char * print_env = getenv("GAUDI_S11_PRINT");
    const bool   print_only = print_env != nullptr && print_env[0] != '\0' &&
                              strcmp(print_env, "0") != 0;
    if (!print_only) {
        if (const char * fake = getenv("GGML_GAUDI_FAKE"); fake != nullptr && fake[0] != '\0') {
            printf("[S11 SKIP] card-only probe (the stub has no TPC engine)\n");
            return 0;
        }
    }

    // ---- variant ----
    std::vector<std::string> kinds = s11_split(getenv("GAUDI_S11_CHUNKS"), ',');
    if (kinds.empty()) {
        kinds = { "add", "add" };
    }
    std::vector<uint32_t> qids;
    for (const std::string & t : s11_split(getenv("GAUDI_S11_QIDS"), ',')) {
        qids.push_back((uint32_t) strtoul(t.c_str(), nullptr, 0));
    }
    if (qids.empty()) {
        qids = { 20u, 24u };
    }
    if (qids.size() == 1) {
        qids.resize(kinds.size(), qids[0]);
    }
    if (qids.size() != kinds.size()) {
        printf("[S11 FAIL] %zu chunks but %zu qids\n", kinds.size(), qids.size());
        return 1;
    }
    for (const std::string & k : kinds) {
        if (k != "add" && k != "wait" && k != "chain") {
            printf("[S11 FAIL] unknown chunk '%s' (add | wait | chain)\n", k.c_str());
            return 1;
        }
    }
    const char * so_env = getenv("GAUDI_S11_SO");
    const std::string so_mode = (so_env != nullptr && so_env[0] != '\0') ? so_env : "slots";
    if (so_mode != "slots" && so_mode != "shared" && so_mode != "none") {
        printf("[S11 FAIL] bad GAUDI_S11_SO '%s'\n", so_mode.c_str());
        return 1;
    }
    const char * reset_env = getenv("GAUDI_S11_RESET");
    const bool   so_reset = reset_env == nullptr || reset_env[0] == '\0' || strcmp(reset_env, "0") != 0;
    const uint32_t n      = gemv_env_u32("GAUDI_S11_N", 4096);
    const uint32_t rounds = gemv_env_u32("GAUDI_S11_ROUNDS", 1);
    const uint32_t sleep_ms = gemv_env_u32("GAUDI_S11_SLEEP", 50);
    const int32_t  target = (int32_t) gemv_env_u32("GAUDI_S11_TARGET", 1);
    // GAUDI_S11_SIGNAL=<mode> appends a completion publish to every producer
    // chunk and points a poll=other wait chunk at that mailbox word.
    //   1 = QMAN lin_dma tail (an engine packet — measured NOT to execute on a
    //       TPC queue: a queue is bound to its engine)
    //   2 = QMAN msg_long to the mailbox word (the message fabric may or may
    //       not decode device memory)
    // It tests the production form of S11's completion: the QMAN publishes the
    // mailbox after the chunk's execute packet (engine barrier), so no extra
    // TPC signal kernel is needed.
    const uint32_t signal_mode = gemv_env_u32("GAUDI_S11_SIGNAL", 0);
    const bool     signal_mailbox = signal_mode != 0;
    // one slot per producer chunk for mode 3 (msg_long can only set, so N
    // producers need N words and a consumer that waits on all of them). A
    // producer is an add/chain chunk on a queue other than the wait chunk's:
    // that is the cross-queue edge S11 has to order. Chunks on the wait's own
    // queue after it are the consumer and must not be in the set.
    uint32_t n_prod  = 0;
    uint32_t wait_qid = qids.empty() ? 0 : qids[0];
    for (size_t i = 0; i < kinds.size(); i++) {
        if (kinds[i] == "wait") {
            wait_qid = qids[i];
            break;
        }
    }
    for (size_t i = 0; i < kinds.size(); i++) {
        if ((kinds[i] == "add" || kinds[i] == "chain") && qids[i] != wait_qid) {
            n_prod++;
        }
    }

    // ---- kernels ----
    const bool has_wait = std::find(kinds.begin(), kinds.end(), "wait") != kinds.end();
    char add_path[640], wait_path[640];
    s11_kernel_path("GAUDI_S11_TEXT", "add_f32_gaudi2.o", add_path, sizeof(add_path));
    s11_kernel_path("GAUDI_S11_WAIT_TEXT", "wait_so_gaudi2.o", wait_path, sizeof(wait_path));
    tpc_elf              add_k, wait_k;
    std::vector<uint8_t> add_elf, wait_elf;  // tpc_binary views into these
    if (!s11_load_elf(add_path, add_elf, add_k)) {
        return 1;
    }
    if (has_wait && !s11_load_elf(wait_path, wait_elf, wait_k)) {
        return 1;
    }

    // ---- device ----
    // PRINT uses the card's SRAM geometry without opening it, so the dump is
    // identical to what a card run would build.
    int      fd        = -1;
    uint64_t sram      = 0x1000fffffd000000ull;
    uint32_t sram_size = 0x3000000;
    hlthunk_session s;
    if (!print_only) {
        fd = open_device_retry();
        if (fd < 0) {
            printf("[S11 FAIL] open\n");
            return 1;
        }
        if (!s.attach(fd)) {
            printf("[S11 FAIL] session attach\n");
            hlthunk_close(fd);
            return 1;
        }
        setenv("GAUDI_SUBMIT", "legacy", 1);

        hlthunk_hw_ip_info hw{};
        if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
            printf("[S11 FAIL] hw_ip\n");
            hlthunk_close(fd);
            return 1;
        }
        sram      = hw.sram_base_address;
        sram_size = hw.sram_size;
    }

    // ---- SRAM layout: [text][a][b][out*][target], CB at GAUDI_S11_CB_OFF ----
    // The data offsets copy tpc_launch's working SRAM layout (a at 0x10000,
    // b 0x20000, out 0x30000) so an address-class difference is the only
    // variable left when the launch faults. GAUDI_S11_CB_OFF (hex) moves the
    // CB slot; the launcher's area is sram+0x1000.
    const uint64_t buf_bytes = (uint64_t) n * sizeof(float);
    const uint64_t buf_slot  = (buf_bytes + 0xFFFF) & ~(uint64_t) 0xFFFF;
    size_t         n_add     = 0;
    for (const std::string & k : kinds) {
        n_add += (k == "add" || k == "chain") ? 1 : 0;
    }
    uint64_t off = 0;
    const uint64_t k_add_off = off;
    off += 0x8000;
    const uint64_t k_wait_off = off;
    off += 0x8000;
    const uint64_t a_off = off;
    off += buf_slot;
    const uint64_t b_off = off;
    off += buf_slot;
    std::vector<uint64_t> out_off(n_add);
    for (size_t i = 0; i < n_add; i++) {
        out_off[i] = off;
        off += buf_slot;
    }
    // reserve four output slots so the CB can be placed at 0x40000
    off = 0x30000 + 4 * buf_slot;
    const uint64_t target_off = off;
    off += 0x10000;
    const uint64_t signal_off = off;  // GAUDI_S11_SIGNAL: QMAN-published word
    off += 0x10000;
    const uint64_t data_end = (off + 0xFFF) & ~(uint64_t) 0xFFF;
    uint64_t       cb_off   = 0x1000;
    if (const char * v = getenv("GAUDI_S11_CB_OFF"); v != nullptr && v[0] != '\0') {
        cb_off = strtoull(v, nullptr, 0) & ~(uint64_t) 0x3F;
    }
    const uint64_t cb_slot = 0x2000;
    off = std::max(data_end, cb_off + cb_slot * kinds.size());
    if (off > sram_size || add_k.tpc_binary_size > 0x10000 ||
        (has_wait && wait_k.tpc_binary_size > 0x10000)) {
        printf("[S11 FAIL] layout needs 0x%llx of SRAM (have 0x%x)\n", (unsigned long long) off,
               sram_size);
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t k_add_va = sram + k_add_off, k_wait_va = sram + k_wait_off;
    const uint64_t a_va     = sram + a_off,     b_va       = sram + b_off;
    const uint64_t target_va = sram + target_off;
    printf("[S11 INFO] sram 0x%llx size 0x%x, %zu chunk(s), N=%u, so=%s reset=%d\n",
           (unsigned long long) sram, sram_size, kinds.size(), n, so_mode.c_str(),
           so_reset ? 1 : 0);

    // ---- data ----
    std::vector<float> a(n, 1.5f), b(n, 2.25f);
    std::vector<int32_t> tgt(1, target);

    // ---- sync objects, per chunk ----
    // The 32-bit SM offset the TPC descriptor carries; the poll address the
    // wait kernel needs is the full 64-bit form (SM window high word).
    constexpr uint64_t SM_LOW = 0x1000007F00000000ull;
    std::vector<uint32_t> so_addr(kinds.size(), 0);
    {
        uint32_t next_slot[4] = { 0, 0, 0, 0 };
        for (size_t i = 0; i < kinds.size(); i++) {
            const uint32_t dcore = gaudi2_qid_dcore(qids[i]);
            if (so_mode == "none") {
                so_addr[i] = 0;
            } else if (so_mode == "shared") {
                so_addr[i] = 0xFC1006D8u;
            } else {
                const uint32_t d = dcore < 4 ? dcore : 0;
                so_addr[i] = gaudi_so_addr(d, next_slot[d]++);
            }
        }
    }
    const char * poll_env = getenv("GAUDI_S11_POLL");
    const std::string poll_mode = (poll_env != nullptr && poll_env[0] != '\0') ? poll_env : "other";
    uint64_t poll_full = 0;
    {
        int other = -1;
        for (size_t i = 0; i < kinds.size(); i++) {
            if (kinds[i] == "add") {
                other = (int) i;
                break;
            }
        }
        if (poll_mode == "other") {
            if (other < 0) {
                printf("[S11 FAIL] poll=other needs an add chunk\n");
                hlthunk_close(fd);
                return 1;
            }
            if (signal_mailbox) {
                poll_full = sram + signal_off;
            } else if (so_mode == "none") {                printf("[S11 FAIL] poll=other needs an SO (so=none)\n");
                hlthunk_close(fd);
                return 1;
            } else {
                poll_full = SM_LOW | so_addr[other];
            }
        } else if (poll_mode == "self") {
            poll_full = SM_LOW | so_addr[0];
        } else {
            poll_full = strtoull(poll_mode.c_str(), nullptr, 0);
        }
    }

    // ---- chunk programs ----
    std::vector<std::vector<uint8_t>> cb_images(kinds.size());
    std::vector<uint32_t>             cb_sizes(kinds.size(), 0);
    std::vector<float>                want;  // expected output per add/chain chunk
    size_t                            out_i     = 0;
    size_t                            last_out  = (size_t) -1;
    size_t                            prod_i    = 0;  // signal slot index (mode 3)
    for (size_t i = 0; i < kinds.size(); i++) {
        tpc::desc d = {};
        if (kinds[i] == "add" || kinds[i] == "chain") {
            // "chain" consumes the previous add's output instead of `a`, so a
            // consumer that ran before its producer produces 1.25 (-1 + 2.25)
            // instead of 6.0 (3.75 + 2.25): the ordering is visible in the data.
            const uint64_t src = kinds[i] == "chain" && last_out != (size_t) -1
                                     ? sram + out_off[last_out]
                                     : a_va;
            d.tensors[0] = tpc::make_tensor_1d(src, n, 4);
            d.tensors[1] = tpc::make_tensor_1d(b_va, n, 4);
            d.tensors[2] = tpc::make_tensor_1d(sram + out_off[out_i], n, 4);
            d.k.kernel_base_lo = (uint32_t) (k_add_va & 0xFFFFFFFFu);
            d.k.kernel_base_hi = (uint32_t) (k_add_va >> 32);
            d.k.tid[0][0]      = 0;
            d.k.tid[0][1]      = (n + 63) / 64;
            want.push_back(kinds[i] == "chain" ? 6.0f : 3.75f);
            last_out = out_i;
            out_i++;
        } else {
            const uint32_t poll_words = signal_mode == 3 ? (n_prod > 0 ? n_prod : 1) : 1;
            d.tensors[0] = tpc::make_tensor_1d(poll_full, poll_words, 4);
            d.tensors[1] = tpc::make_tensor_1d(target_va, 1, 4);
            d.k.kernel_base_lo = (uint32_t) (k_wait_va & 0xFFFFFFFFu);
            d.k.kernel_base_hi = (uint32_t) (k_wait_va >> 32);
            d.k.tid[0][0]      = 0;
            d.k.tid[0][1]      = 1;
        }
        d.so.message = so_mode == "none" ? 0u : 0x80000001u;
        d.so.addr    = so_addr[i];
        d.k.kernel_config = tpc::default_kernel_config(0);
        d.k.kernel_id     = 0;

        cb::builder prog;
        if (so_reset && so_mode != "none") {
            prog.msg_short_sob((uint16_t) (so_addr[i] & 0xFFFFu), 0, cb::sob_op::set,
                               cb::barrier::none);
        }
        // GAUDI_S11_EB=1 puts the engine barrier on the execute packet (the
        // launcher's form). Default off matches tpc_launch, which the card
        // accepts (compose hands it GAUDI_TPC_EB="" and atoi("")==0).
        const bool exec_eb = gemv_env_u32("GAUDI_S11_EB", 0) != 0;
        tpc::build_program(prog, d, kinds[i] == "wait" ? k_wait_va : k_add_va, nullptr, 0, exec_eb);
        if (signal_mailbox && (kinds[i] == "add" || kinds[i] == "chain") && qids[i] != wait_qid) {
            // Publish after the execute packet retires (the engine barrier on
            // the execute holds the QMAN until the TPC is done). Mode 3 gives
            // every producer its own slot; msg_long can only set, so several
            // producers sharing one word would look like a single completion.
            const uint64_t slot = sram + signal_off + (signal_mode == 3 ? 4 * prod_i : 0);
            if (signal_mode >= 2) {
                prog.msg_long(slot, 1, cb::barrier::none);
            } else {
                prog.lin_dma(sram + target_off, slot, 4, cb::barrier::none);
            }
            prod_i++;
        }
        prog.align_to(64);
        cb_images[i].assign(prog.bytes().begin(), prog.bytes().end());
        cb_sizes[i] = (uint32_t) cb_images[i].size();
        if (cb_sizes[i] > 0x2000) {
            printf("[S11 FAIL] chunk %zu CB %u B overflows the 0x2000 slot\n", i, cb_sizes[i]);
            hlthunk_close(fd);
            return 1;
        }
        printf("[S11 INFO] chunk %zu %-4s qid %-3u dcore %u so 0x%08x cb %u B\n", i,
               kinds[i].c_str(), qids[i], gaudi2_qid_dcore(qids[i]), so_addr[i], cb_sizes[i]);
        if (print_only || g_dump) {
            printf("%s", tpc::desc_dump(d, 3, kinds[i].c_str()).c_str());
        }
    }
    if (has_wait) {
        printf("[S11 INFO] wait polls 0x%llx for >= %d\n", (unsigned long long) poll_full, target);
    }
    if (g_dump) {
        for (size_t i = 0; i < kinds.size(); i++) {
            char tag[32];
            snprintf(tag, sizeof(tag), "s11_cb%zu", i);
            dump_cb(tag, cb_images[i].data(), cb_sizes[i]);
        }
    }
    if (print_only) {
        return 0;
    }

    // ---- stage ----
    std::vector<float> zero(n, -1.0f);
    bool ok = sram_write(fd, s, k_add_va, add_k.tpc_binary, add_k.tpc_binary_size, "k_add");
    if (ok && has_wait) {
        ok = sram_write(fd, s, k_wait_va, wait_k.tpc_binary, wait_k.tpc_binary_size, "k_wait");
    }
    if (ok) {
        ok = sram_write(fd, s, a_va, a.data(), a.size() * sizeof(float), "a") &&
             sram_write(fd, s, b_va, b.data(), b.size() * sizeof(float), "b");
    }
    if (ok && has_wait) {
        ok = sram_write(fd, s, target_va, tgt.data(), sizeof(int32_t), "target");
    }
    if (ok && signal_mailbox) {
        const int32_t zero32 = 0;
        ok = sram_write(fd, s, sram + signal_off, &zero32, sizeof(zero32), "signal");
        printf("[S11 INFO] QMAN signal word at 0x%llx\n", (unsigned long long) (sram + signal_off));
    }
    for (size_t i = 0; i < n_add && ok; i++) {
        ok = sram_write(fd, s, sram + out_off[i], zero.data(), zero.size() * sizeof(float), "out");
    }
    for (size_t i = 0; i < kinds.size() && ok; i++) {
        ok = sram_write(fd, s, sram + cb_off + (uint64_t) i * cb_slot, cb_images[i].data(),
                        cb_sizes[i], "cb");
    }
    if (!ok) {
        printf("[S11 FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    const char * verify_env = getenv("GAUDI_S11_NO_VERIFY");
    const bool   verify = verify_env == nullptr || verify_env[0] == '\0' ||
                          strcmp(verify_env, "0") == 0;
    // the CB is what the QMAN executes: a zeroed one yields a descriptor with
    // kernel_base = 0 and the TPC dies in `tpc_illegal_instruction` / ECC at 0
    if (verify) {
        std::vector<uint8_t> back(add_k.tpc_binary_size, 0);
        if (!sram_read(fd, s, k_add_va, back.data(), back.size()) ||
            memcmp(back.data(), add_k.tpc_binary, back.size()) != 0) {
            printf("[S11 FAIL] kernel .text at 0x%llx does not read back (%u B)\n",
                   (unsigned long long) k_add_va, add_k.tpc_binary_size);
            hlthunk_close(fd);
            return 1;
        }
        printf("[S11 INFO] .text at 0x%llx reads back exact\n", (unsigned long long) k_add_va);
        for (size_t i = 0; i < kinds.size(); i++) {
            std::vector<uint8_t> cbk(cb_sizes[i], 0);
            if (!sram_read(fd, s, sram + cb_off + (uint64_t) i * cb_slot, cbk.data(), cbk.size())) {
                printf("[S11 FAIL] CB%zu readback\n", i);
                hlthunk_close(fd);
                return 1;
            }
            if (memcmp(cbk.data(), cb_images[i].data(), cb_sizes[i]) != 0) {
                printf("[S11 FAIL] CB%zu at 0x%llx does not read back (staged %u B)\n", i,
                       (unsigned long long) (sram + cb_off + (uint64_t) i * cb_slot), cb_sizes[i]);
                hlthunk_close(fd);
                return 1;
            }
            printf("[S11 INFO] CB%zu at 0x%llx reads back exact\n", i,
                   (unsigned long long) (sram + cb_off + (uint64_t) i * cb_slot));
        }
    }

    // ---- one CS, N chunks ----
    std::vector<hlthunk_session::cb_at> cbs;
    for (size_t i = 0; i < kinds.size(); i++) {
        cbs.push_back({ sram + cb_off + (uint64_t) i * cb_slot, cb_sizes[i], qids[i] });
    }
    bool     cs_ok = true;
    uint32_t st    = 0;
    double   ms    = 0.0;
    // GAUDI_S11_SUBMIT=single sends a one-chunk CS through submit_at (the
    // tpc_launch path) instead of submit_at_group, for A/B on the card.
    const char * submit_env = getenv("GAUDI_S11_SUBMIT");
    const bool   submit_single = submit_env != nullptr && submit_env[0] != '\0' &&
                                 strcmp(submit_env, "group") != 0 && cbs.size() == 1;
    for (uint32_t r = 0; r < rounds && cs_ok; r++) {
        const auto t0  = std::chrono::steady_clock::now();
        const uint64_t seq = submit_single
                                 ? s.submit_at(cbs[0].cb_va, cbs[0].cb_size, cbs[0].qid)
                                 : s.submit_at_group(cbs.data(), (uint32_t) cbs.size());
        cs_ok = seq != 0 && s.wait(seq, g_timeout_us, &st);
        const auto t1 = std::chrono::steady_clock::now();
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("[S11 INFO] round %u: seq %llu status %u %.1f ms\n", r, (unsigned long long) seq, st,
               ms);
    }
    if (!cs_ok) {
        printf("[S11 FAIL] CS did not complete (status %u) after %.1f ms\n", st, ms);
        hlthunk_close(fd);
        return 1;
    }
    usleep((useconds_t) sleep_ms * 1000);

    // ---- readback ----
    uint32_t bad = 0;
    for (size_t i = 0; i < n_add; i++) {
        std::vector<float> got(n, 0.0f);
        if (!sram_read(fd, s, sram + out_off[i], got.data(), got.size() * sizeof(float))) {
            printf("[S11 FAIL] readback out%zu\n", i);
            hlthunk_close(fd);
            return 1;
        }
        uint32_t miss = 0;
        const float expect = i < want.size() ? want[i] : 3.75f;
        for (uint32_t j = 0; j < n; j++) {
            if (got[j] != expect) {
                if (miss < 3) {
                    printf("[S11 INFO] out%zu[%u] = %.6f (want %.2f)\n", i, j, got[j], expect);
                }
                miss++;
            }
        }
        printf("[S11 %s] out%zu: %u mismatches\n", miss == 0 ? "PASS" : "FAIL", i, miss);
        bad += miss;
    }
    char variant[128];
    snprintf(variant, sizeof(variant), "%zu chunk(s) so=%s reset=%d", kinds.size(), so_mode.c_str(),
             so_reset ? 1 : 0);
    printf("[S11 RESULT] %s: %.1f ms last CS, status %u, %u mismatches\n",
           bad == 0 ? "PASS" : "FAIL", ms, st, bad);
    printf("[S11 VARIANT] %s\n", variant);
    hlthunk_close(fd);
    return bad == 0 ? 0 : 1;
}

// ⑥½ fence_multi (S26, h67, 2026-11-05): can ONE monitor fire serve TWO waits?
//
// The carrier's remaining deadlock is a spent fire. A monitor fires once when
// the producer's SOB crosses its arm threshold; the first consumer's
// `packet_fence{dec=1}` consumes that write and returns the counter to 0; every
// later consumer on the same queue and fence id then waits for a write that can
// never come again (FINDINGS §27.5). This rung asks the two questions that
// decide the redesign with no model run and no launcher code:
//
//   GAUDI_FENCE_MULTI_N=1  control: one wait after one producer write (must pass)
//   GAUDI_FENCE_MULTI_N=2  two waits, SAME fence id, same target
//   GAUDI_FENCE_MULTI_DEC  the dec both waits carry (default 1)
//   GAUDI_FENCE_MULTI_ID / _TARGET  fence id (0-3) and 8-bit target (default 1)
//
// n=2 dec=1 is the negative — the second wait must stall (one reset, the
// budget). n=2 dec=0 asks whether a STANDING value satisfies every later wait,
// which is the vendor's semaphore shape (their `Fence(WaitID, target, dec=0)`
// defaults dec to zero). The rung waits for the producer to retire before the
// first wait is submitted, so "the fire was spent" is not a race.
int rung_fence_multi() {
    uint32_t env_u32(const char * name, uint32_t dflt);

    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[FMULTI FAIL] no session\n");
        return 1;
    }
    // the default transport is the sched-ARC envelope; every rung that submits
    // a raw CB forces the legacy route (submitting the envelope with these
    // monitor/SOB addresses faults the QMAN: "CQ AXI HBW error" + PMMU).
    setenv("GAUDI_SUBMIT", "legacy", 1);

    // qid 132 — the queue whose derived fence address 0x1000007FFC60A290 is the
    // one card-proven by `sob_fence0 --lbwprobe` and §13 ("before=0, after=1").
    // GAUDI_FENCE_MULTI_QID selects another queue: the launcher runs its fences
    // on the dcore0 TPC queues (20/24/28/32/36/40), which this rung had never
    // exercised.
    const uint32_t qx =
        g_qid_override ? g_qid_override : env_u32("GAUDI_FENCE_MULTI_QID", gaudi2_tpc_qid(18));
    const uint32_t qy       = qx + 4;
    const uint32_t dcore    = gaudi2_qid_dcore(qx);
    const uint32_t q_stream = qx % GAUDI2_PQ_PER_QMAN;
    const uint32_t fence_id = env_u32("GAUDI_FENCE_MULTI_ID", 0) & 0x3;
    const uint32_t n        = std::max<uint32_t>(1, env_u32("GAUDI_FENCE_MULTI_N", 1) & 0xF);
    const uint32_t dec      = env_u32("GAUDI_FENCE_MULTI_DEC", 1) & 0xF;
    const uint32_t target   = env_u32("GAUDI_FENCE_MULTI_TARGET", 1) & 0xFF;
    // the arm threshold and the value the monitor's action writes; they differ
    // from `target` only in the two-edge sequence, where one monitor fires late
    // and must release a wait that is already stalled.
    const uint32_t arm_thr  = env_u32("GAUDI_FENCE_MULTI_ARM", 1) & 0x7FFF;
    const uint32_t pay_data = env_u32("GAUDI_FENCE_MULTI_DATA", 1) & 0xFFFFFFFFu;
    const bool     seq_mode = env_u32("GAUDI_FENCE_MULTI_SEQ", 0) != 0;

    const uint64_t faddr = scal_init_dccm_block(gaudi2_queue_to_arc_cpu(qx)) + QMAN_DCCM_WINDOW +
                           0x290ull + 0x14ull * fence_id + 4ull * q_stream;

    smsync::sm_ids & id_pool = smsync::sm_ids::instance();
    if (!id_pool.ensure(fd, dcore, &s.hw_ip())) {
        printf("[FMULTI FAIL] sm id pool dcore %u\n", dcore);
        return 1;
    }
    // id 0 is the FW's: `sob_fence0` burns one acquisition before it takes its
    // ids, and its card-proven run used mon 1/2 sob 1/2. Taking id 0 here faults
    // the QMAN on the very first arm CB.
    id_pool.acquire(dcore, 1);
    const smsync::sm_id_range own = id_pool.acquire(dcore, 1);
    const smsync::sm_id_range first = id_pool.first(dcore);
    printf("[FMULTI POOL] dcore %u first sob %u mon %u cq %u | own sob %u mon %u\n", dcore,
           first.sob, first.mon, first.cq, own.sob, own.mon);
    const uint32_t mon = env_u32("GAUDI_FENCE_MULTI_MON", own.mon) & 0x7FF;
    const uint32_t sob = env_u32("GAUDI_FENCE_MULTI_SOB", own.sob) & 0x1FFF;

    const auto read_cfg = [&](uint64_t a, uint32_t * o) -> bool { return gaudi_cfg_read(fd, a, o); };
    printf("[FMULTI ADDR] qid %u/%u dcore %u stream %u; fence %u -> 0x%llx; mon %u sob %u; n=%u dec=%u "
           "target=%u\n", qx, qy, dcore, q_stream, fence_id, (unsigned long long) faddr, mon, sob, n,
           dec, target);

    // submit one CB and wait for its CS, holding the buffer for the whole time:
    // freeing it right after submit_group destroys a buffer the device may still
    // be executing, and the CS then never retires (measured: seq 1, status 0xFFFF
    // on every arm until this was fixed).
    const auto submit_wait = [&](const cb::builder & b, uint32_t qid, uint64_t * seq_out) -> bool {
        hlthunk_session::cb_buffer cbs{};
        uint32_t                      pay = (uint32_t) b.bytes().size();
        if (!s.alloc_cb(cbs, pay)) {
            printf("[FMULTI FAIL] CB alloc\n");
            return false;
        }
        memcpy(cbs.host, b.bytes().data(), pay);
        const uint64_t seq = s.submit_group(&cbs, &pay, 1, qid);
        uint32_t       st  = 0xFFFF;
        const bool     ok  = seq != 0 && s.wait(seq, g_timeout_us, &st);
        s.free_cb(cbs);
        if (seq_out != nullptr) {
            *seq_out = seq;
        }
        return ok;
    };

    // the arm: SOB to 0, monitor watches it (== 1) and writes 1 into the consumer
    // QMAN's fence register. Submitted and WAITED for before the producer runs —
    // a monitor compares on a write edge, so a late arm misses it entirely.
    cb::builder arm;
    arm.msg_long(smsync::sob_addr(dcore, sob), sm_objs::SOB_LONG_RESET, cb::barrier::none);
    arm.msg_long(smsync::sob_addr(dcore, sob), 0, cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::config),
                 sm_objs::mon_config_word(false, false, 0, true), cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::pay_addrh), (uint32_t) (faddr >> 32),
                 cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::pay_addrl), (uint32_t) faddr,
                 cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::pay_data), pay_data, cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::arm),
                 sm_objs::mon_arm_for_sob(sob, (uint16_t) arm_thr, /*equal*/ true), cb::barrier::none);
    arm.nop();
    uint64_t       seq_a = 0;
    const bool     ok_a  = submit_wait(arm, qx, &seq_a);
    uint32_t       f0 = 0, f1 = 0, f2 = 0;
    const bool     rb0 = read_cfg(faddr, &f0);
    printf("[FMULTI arm] %s (seq %llu); fence before the producer 0x%08x%s\n",
           ok_a ? "PASS" : "FAIL", (unsigned long long) seq_a, rb0 ? f0 : 0,
           rb0 ? "" : " [read failed]");
    if (!ok_a) {
        hlthunk_close(fd);
        return 1;
    }

    if (env_u32("GAUDI_FENCE_MULTI_TPC", 0) != 0) {
        // ---- the decisive variant: the producer is a TPC DESCRIPTOR's SO write
        // (the engine writes the SOB on retirement, §15) and the gate is
        // submitted FIRST, so it is stalled when the signal arrives. This is the
        // launcher's exact shape; a QMAN msg_long producer already passes
        // (§27.9), so only the producer's identity differs.
        char def_path[512];
        snprintf(def_path, sizeof(def_path), "%s/signal_gaudi2.o", GAUDI_KERNEL_ELF_DIR);
        const char * path = getenv("GAUDI_SIGNAL_TEXT");
        if (path == nullptr || path[0] == '\0') {
            path = access(def_path, R_OK) == 0 ? def_path : "kernels/signal_gaudi2.o";
        }
        FILE * f = path != nullptr ? fopen(path, "rb") : nullptr;
        if (f == nullptr) {
            printf("[FMULTI FAIL] no kernel at %s\n", path != nullptr ? path : "(null)");
            hlthunk_close(fd);
            return 1;
        }
        std::vector<uint8_t> elf;
        {
            uint8_t chunk[4096];
            size_t  got;
            while ((got = fread(chunk, 1, sizeof(chunk), f)) > 0) {
                elf.insert(elf.end(), chunk, chunk + got);
            }
            fclose(f);
        }
        tpc_elf     tpc;
        std::string err;
        if (!load_tpc_elf(elf.data(), elf.size(), tpc, err)) {
            printf("[FMULTI FAIL] %s\n", err.c_str());
            hlthunk_close(fd);
            return 1;
        }
        hlthunk_hw_ip_info hw{};
        if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
            printf("[FMULTI FAIL] hw_ip\n");
            hlthunk_close(fd);
            return 1;
        }
        const uint64_t sram = hw.sram_base_address;
        const uint64_t k_va = sram + 0x00000;
        const uint64_t v_va = sram + 0x10000;
        const uint64_t c_va = sram + 0x20000;
        std::vector<uint32_t> val(1, 0x1234u), ctl(1, 0);
        if (!sram_write(fd, s, k_va, tpc.tpc_binary, tpc.tpc_binary_size, "kernel") ||
            !sram_write(fd, s, v_va, val.data(), sizeof(uint32_t), "value") ||
            !sram_write(fd, s, c_va, ctl.data(), sizeof(uint32_t), "control")) {
            printf("[FMULTI FAIL] staging\n");
            hlthunk_close(fd);
            return 1;
        }
        // the descriptor's 32-bit SO offset for this object
        const uint32_t so_off = 0xFC100000u + (dcore < 4 ? dcore : 0u) * 0x200000u + sob * 4u;

        // h68 item 1: does a gate retire when it is submitted BEHIND an
        // `exec_eng_barrier`ed TPC launch on its OWN queue? Every rung so far
        // has put the gate first on a queue that runs only QMAN packets, or
        // moved the launch to another queue — while the launcher's gate chunk
        // always lands behind that queue's launches. `GAUDI_FENCE_MULTI_GATE_AFTER=1`
        // launches the same kernel on qx first (so.message = 0: no signal, it
        // must not fire the monitor) and does NOT wait for it, so the gate is
        // physically queued behind a live engine launch. The producer on qy is
        // unchanged.
        const bool gate_after = env_u32("GAUDI_FENCE_MULTI_GATE_AFTER", 0) != 0;
        uint64_t   seq_warm   = 0;
        hlthunk_session::cb_buffer warm_cb{};
        if (gate_after) {
            tpc::desc dw          = {};
            dw.tensors[0]         = tpc::make_tensor_1d(v_va, 1, 4);
            dw.tensors[1]         = tpc::make_tensor_1d(c_va, 1, 4);
            dw.so.message         = 0;  // no completion write: this launch is only "company"
            dw.so.addr            = so_off;
            dw.k.kernel_base_lo   = (uint32_t) (k_va & 0xFFFFFFFFu);
            dw.k.kernel_base_hi   = (uint32_t) (k_va >> 32);
            dw.k.tid[0][1]        = 1;
            dw.k.kernel_config    = tpc::default_kernel_config(0);
            cb::builder tw;
            tpc::build_program(tw, dw, k_va, nullptr, /*pulses*/ 0, /*exec_eng_barrier*/ true);
            uint32_t wpay = (uint32_t) tw.bytes().size();
            if (!s.alloc_cb(warm_cb, wpay)) {
                printf("[FMULTI FAIL] warm cb\n");
                hlthunk_close(fd);
                return 1;
            }
            memcpy(warm_cb.host, tw.bytes().data(), wpay);
            seq_warm = s.submit_group(&warm_cb, &wpay, 1, qx);  // NOT waited
            printf("[FMULTI tpc] warm launch on the GATE queue qid %u (seq %llu); the gate goes "
                   "behind it\n", qx, (unsigned long long) seq_warm);
        }

        // the gate: it must be stalled when the signal lands
        cb::builder wg;
        wg.fence((uint8_t) fence_id, (uint8_t) dec, (uint8_t) target);
        wg.nop();
        wg.align_to(64);
        hlthunk_session::cb_buffer gcb{};
        uint32_t                   gpay = (uint32_t) wg.bytes().size();
        if (!s.alloc_cb(gcb, gpay)) {
            printf("[FMULTI FAIL] gate cb\n");
            hlthunk_close(fd);
            return 1;
        }
        memcpy(gcb.host, wg.bytes().data(), gpay);
        const uint64_t seq_g = s.submit_group(&gcb, &gpay, 1, qx);
        usleep(2000);
        uint32_t f_mid = 0;
        read_cfg(faddr, &f_mid);
        printf("[FMULTI tpc] gate(target %u) submitted and stalled? fence 0x%08x; now launching the "
               "TPC that writes the SOB\n", target, f_mid);

        tpc::desc d        = {};
        d.tensors[0]       = tpc::make_tensor_1d(v_va, 1, 4);
        d.tensors[1]       = tpc::make_tensor_1d(c_va, 1, 4);
        d.so.message       = arm_thr;  // the engine writes this on retirement
        d.so.addr          = so_off;
        d.k.kernel_base_lo = (uint32_t) (k_va & 0xFFFFFFFFu);
        d.k.kernel_base_hi = (uint32_t) (k_va >> 32);
        d.k.tid[0][1]      = 1;
        d.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder t;
        tpc::build_program(t, d, k_va, nullptr, /*pulses*/ 0, /*exec_eng_barrier*/ true);
        const bool ok_t = submit_wait(t, qy, nullptr);  // producer on ANOTHER queue
        uint32_t   st_g = 0xFFFF;
        const bool ok_g = seq_g != 0 && s.wait(seq_g, g_timeout_us, &st_g);
        s.free_cb(gcb);
        if (gate_after) {
            uint32_t st_w = 0xFFFF;
            const bool ok_w = seq_warm != 0 && s.wait(seq_warm, g_timeout_us, &st_w);
            s.free_cb(warm_cb);
            printf("[FMULTI tpc] warm launch on the gate queue: %s\n", ok_w ? "RETIRED" : "DID NOT RETIRE");
        }
        uint32_t sob_now = 0, f_end = 0;
        read_cfg(smsync::sob_addr(dcore, sob), &sob_now);
        read_cfg(faddr, &f_end);
        printf("[FMULTI tpc] launch %s; sob 0x%08x; stalled gate %s (fence 0x%08x)\n",
               ok_t ? "PASS" : "FAIL", sob_now, ok_g ? "RELEASED" : "STILL STALLED", f_end);
        cb::builder dis2;
        dis2.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::config), 0, cb::barrier::none);
        dis2.nop();
        submit_wait(dis2, qx, nullptr);
        hlthunk_close(fd);
        printf("[FMULTI %s %s] %san engine's SO write %s the gate\n",
               gate_after ? "tpcafter" : "TPCPROD", (ok_t && ok_g) ? "PASS" : "FAIL",
               gate_after ? "with a TPC launch ahead of the gate on the same queue, " : "",
               ok_g ? "releases" : "does NOT release");
        return (ok_t && ok_g) ? 0 : 1;
    }

    cb::builder prod;
    prod.msg_long(smsync::sob_addr(dcore, sob), sm_objs::sob_obj_word(1, false, true),
                  cb::barrier::none);
    prod.nop();
    uint64_t   seq_p = 0;
    const bool ok_p  = submit_wait(prod, qy, &seq_p);
    const bool rb1   = read_cfg(faddr, &f1);
    uint32_t   sob_v = 0;
    read_cfg(smsync::sob_addr(dcore, sob), &sob_v);
    printf("[FMULTI prod] %s; sob 0x%08x; fence after the producer 0x%08x%s | payload_data was 1, "
           "target %u\n", ok_p ? "PASS" : "FAIL", sob_v, rb1 ? f1 : 0, rb1 ? "" : " [read failed]",
           target);

    if (seq_mode) {
        // ---- two edges on ONE fence id and ONE late monitor fire -----------
        // A wait is submitted while the producer is still at 1 and the monitor
        // is armed at 2, so nothing has fired yet. Then the producer advances to
        // 2 and the monitor writes 2 into the register that wait is watching.
        // The questions: does the stalled wait retire on that later write (i.e.
        // is a shared register safe when the value only rises), and does a
        // following wait still see the standing value?
        cb::builder wa;
        wa.fence((uint8_t) fence_id, 0 /*dec*/, (uint8_t) target);
        wa.nop();
        hlthunk_session::cb_buffer wa_cb{};
        uint32_t                   wa_pay = (uint32_t) wa.bytes().size();
        if (!s.alloc_cb(wa_cb, wa_pay)) {
            printf("[FMULTI FAIL] CB alloc\n");
            hlthunk_close(fd);
            return 1;
        }
        memcpy(wa_cb.host, wa.bytes().data(), wa_pay);
        const uint64_t seq_wa = s.submit_group(&wa_cb, &wa_pay, 1, qx);
        printf("[FMULTI edge A] wait(target %u, dec 0) submitted while the SOB is 1 and the arm is %u\n",
               target, arm_thr);
        usleep(2000);  // let it be dispatched and stall before the producer moves
        cb::builder prod2;
        prod2.msg_long(smsync::sob_addr(dcore, sob), sm_objs::sob_obj_word(1, false, true),
                       cb::barrier::none);
        prod2.nop();
        const bool ok_p2 = submit_wait(prod2, qy, nullptr);
        uint32_t   st2   = 0xFFFF;
        const bool ok_wa = seq_wa != 0 && s.wait(seq_wa, g_timeout_us, &st2);
        s.free_cb(wa_cb);
        uint32_t sob_now = 0, f_now = 0;
        read_cfg(smsync::sob_addr(dcore, sob), &sob_now);
        read_cfg(faddr, &f_now);
        printf("[FMULTI edge A] %s after the producer reached %u (fence 0x%08x)\n",
               ok_wa ? "RETIRED" : "STALLED", sob_now, f_now);
        cb::builder wc;
        wc.fence((uint8_t) fence_id, 0, (uint8_t) arm_thr);
        wc.nop();
        const bool ok_wc = submit_wait(wc, qx, nullptr);
        printf("[FMULTI edge C] wait(target %u, dec 0) on the standing value: %s\n", arm_thr,
               ok_wc ? "RETIRED" : "STALLED");

        // the reset action: a fence register has no register write path (a WREG_32
        // to CP_FENCE0_RDATA is a no-op), so zeroing it at a wrap must be a
        // monitor action too. The register holds `pay_data` from edge A, so a
        // readback of 0 after a payload-0 fire is what proves it.
        cb::builder ra;
        ra.msg_long(sm_glbl::objs_base(dcore) + sm_objs::MON_STATUS_REG + (uint64_t) mon * 4, 0,
                    cb::barrier::none);  // a fired monitor keeps its status; clear it to re-arm
        ra.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::pay_data), 0, cb::barrier::none);
        ra.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::arm),
                    sm_objs::mon_arm_for_sob(sob, (uint16_t) (arm_thr + 1), /*equal*/ true),
                    cb::barrier::none);
        ra.nop();
        const bool ok_ra = submit_wait(ra, qx, nullptr);
        cb::builder p3;
        p3.msg_long(smsync::sob_addr(dcore, sob), sm_objs::sob_obj_word(1, false, true),
                    cb::barrier::none);
        p3.nop();
        const bool ok_p3 = submit_wait(p3, qy, nullptr);
        uint32_t   f_zero = 0xDEADBEEF;
        read_cfg(faddr, &f_zero);
        printf("[FMULTI reset-monitor] fence 0x%08x after a payload-0 fire (held %u) -> %s\n", f_zero,
               pay_data, f_zero == 0 ? "ZEROED" : "NOT ZEROED");
        cb::builder dis2;
        dis2.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::config), 0, cb::barrier::none);
        dis2.nop();
        submit_wait(dis2, qx, nullptr);
        hlthunk_close(fd);
        const bool all_ok = ok_p2 && ok_wa && ok_wc && ok_ra && ok_p3 && f_zero == 0;
        printf("[FMULTI SEQ %s] late fire released a stalled wait: %s; standing value served a "
               "later wait: %s; a payload-0 fire zeroed the register: %s\n", all_ok ? "PASS" : "FAIL",
               ok_wa ? "yes" : "no", ok_wc ? "yes" : "no", f_zero == 0 ? "yes" : "no");
        return all_ok ? 0 : 1;
    }

    // the waits, one CS each, in FIFO order on the consumer queue, and each
    // waited for before the next is submitted
    uint32_t passed = 0;
    for (uint32_t i = 0; i < n; i++) {
        cb::builder c;
        c.fence((uint8_t) fence_id, (uint8_t) dec, (uint8_t) target);
        c.nop();
        const bool     ok  = submit_wait(c, qx, nullptr);
        read_cfg(faddr, &f2);
        printf("[FMULTI wait %u] %s (dec %u target %u) fence after 0x%08x\n", i, ok ? "RETIRED" : "STALLED",
               dec, target, f2);
        if (!ok) {
            break;
        }
        passed++;
    }

    // disarm: an armed monitor firing into a released context resets the card
    cb::builder dis;
    dis.msg_long(smsync::mon_addr(dcore, mon, smsync::mon_reg::config), 0, cb::barrier::none);
    dis.nop();
    const bool     dis_ok = submit_wait(dis, qx, nullptr);
    (void) dis_ok;
    hlthunk_close(fd);

    printf("[FMULTI %s] %u/%u waits retired with dec=%u target=%u (one monitor fire)\n",
           passed == n ? "PASS" : "FAIL", passed, n, dec, target);
    return passed == n ? 0 : 1;
}


//
// The fence gate is card-proven (`sob_fence0`), but its producer side still
// needs an event the CP cannot fake: a QMAN msg_long in the producer's CB — or
// in a later chunk on the same queue — is dispatched without waiting for the
// engine (kernels/sync_gaudi2.h states it and the h27/h29 record measured it).
// Only the kernel itself knows when the work is done, which is why h29 publishes
// from the kernel prologue. A monitor can only watch an SOB, so the carrier's
// shape depends on one bit: does that same store decode when its target is an
// SM sync object at 0x1000007FFC1xxxxx?
//
// One kernel (kernels/signal_gaudi2.c), three launches:
//   control      : store to a plain SRAM word, desc.so.message = 0 (must land —
//                  proves the kernel and the descriptor)
//   SO signal    : the same launch with desc.so.message = 0x80000001 (the
//                  engine's add-1 on retirement) — does the SOB move?
//   GAUDI_SOSIG_STORE=1 adds the kernel-store arm: the same store aimed at the
//   SOB's own address (kept because its negative is the reason the signal arm
//   matters: a TPC global store into the SM window is dropped with no fault).
// Every SOB readback goes through the cfg read (0x12345 is not a privileged
// sentinel on silicon — it may be real data), and the SO is zeroed first so a
// signal cannot be confused with a stale value.
//
// A negative may cost a device reset: an undecodable TPC store is an AXI error
// and the driver resets on FD close. That is the price of the one measurement
// that decides whether the ordering carrier can lose its spin.
// ⑥¾ fence_cycle (S26, h68, 2026-11-06): a PLACEMENT-induced cycle.
//
// Two queues on one dcore, two independent launches, two gates. Nothing in the
// dependency graph is cyclic — A depends only on L1, B only on L0, and L0/L1
// are leaves — but the per-queue order interleaves them:
//
//   q0:  [gate A: waits S1]  [launch L0 -> writes S0]
//   q1:  [gate B: waits S0]  [launch L1 -> writes S1]
//
// Each launch sits behind the other's gate, so the pass can never progress.
// The launcher's passes have exactly this shape whenever an op's gate is
// followed on its queue by launches that another queue's gate counts
// (FINDINGS §27.28/§27.29), and no arm-target formula can see across it.
//
// PASS  = both gates retire  -> the placement is safe, the launcher's stall is
//                               something else
// FAIL  = neither retires    -> a gate may not share a queue with unrelated
//                               later work; the carrier needs a dedicated gate
//                               queue or per-op tokens
int rung_fence_cycle() {
    uint32_t env_u32(const char * name, uint32_t dflt);

    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[FCYCLE FAIL] no session\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);

    const uint32_t q0      = g_qid_override ? g_qid_override : gaudi2_tpc_qid(18);
    const uint32_t q1      = q0 + 4;
    const uint32_t dcore   = gaudi2_qid_dcore(q0);
    const uint32_t wait_us = env_u32("GAUDI_FCYCLE_WAIT_US", 5000000);

    const auto fence_addr = [](uint32_t qid) -> uint64_t {
        return scal_init_dccm_block(gaudi2_queue_to_arc_cpu(qid)) + QMAN_DCCM_WINDOW + 0x290ull +
               4ull * (qid % GAUDI2_PQ_PER_QMAN);
    };

    smsync::sm_ids & id_pool = smsync::sm_ids::instance();
    if (!id_pool.ensure(fd, dcore, &s.hw_ip())) {
        printf("[FCYCLE FAIL] sm id pool dcore %u\n", dcore);
        return 1;
    }
    id_pool.acquire(dcore, 1);  // id 0 belongs to the FW
    const smsync::sm_id_range a = id_pool.acquire(dcore, 1);
    const smsync::sm_id_range b = id_pool.acquire(dcore, 1);
    const uint64_t fa = fence_addr(q0), fb = fence_addr(q1);
    printf("[FCYCLE ADDR] q0 %u q1 %u dcore %u | mon %u sob %u -> 0x%llx | mon %u sob %u -> 0x%llx\n",
           q0, q1, dcore, a.mon, a.sob, (unsigned long long) fa, b.mon, b.sob,
           (unsigned long long) fb);

    // --- the two monitors ----------------------------------------------------
    // A: gate on q0, released by S1 (written by L1 on q1)
    // B: gate on q1, released by S0 (written by L0 on q0)
    cb::builder arm;
    for (int k = 0; k < 2; k++) {
        const smsync::sm_id_range & m  = k == 0 ? a : b;
        const uint64_t              fa_ = k == 0 ? fa : fb;
        arm.msg_long(smsync::mon_addr(dcore, m.mon, smsync::mon_reg::config),
                     sm_objs::mon_config_word(false, false, 0, true), cb::barrier::none);
        arm.msg_long(smsync::mon_addr(dcore, m.mon, smsync::mon_reg::pay_addrh),
                     (uint32_t) (fa_ >> 32), cb::barrier::none);
        arm.msg_long(smsync::mon_addr(dcore, m.mon, smsync::mon_reg::pay_addrl), (uint32_t) fa_,
                     cb::barrier::none);
        arm.msg_long(smsync::mon_addr(dcore, m.mon, smsync::mon_reg::pay_data), 1, cb::barrier::none);
    }
    arm.msg_long(smsync::mon_addr(dcore, a.mon, smsync::mon_reg::arm),
                 sm_objs::mon_arm_for_sob(b.sob, 1, /*equal*/ true), cb::barrier::none);
    arm.msg_long(smsync::mon_addr(dcore, b.mon, smsync::mon_reg::arm),
                 sm_objs::mon_arm_for_sob(a.sob, 1, /*equal*/ true), cb::barrier::none);
    arm.nop();

    std::vector<hlthunk_session::cb_buffer> held;  // keep every unwaited CB alive
    std::vector<uint64_t>                   seqs;
    const auto push = [&](const cb::builder & cb, uint32_t qid) -> bool {
        hlthunk_session::cb_buffer cbs{};
        uint32_t                   pay = (uint32_t) cb.bytes().size();
        if (!s.alloc_cb(cbs, pay)) {
            printf("[FCYCLE FAIL] CB alloc\n");
            return false;
        }
        memcpy(cbs.host, cb.bytes().data(), pay);
        const uint64_t seq = s.submit_group(&cbs, &pay, 1, qid);
        held.push_back(cbs);
        seqs.push_back(seq);
        return seq != 0;
    };
    const auto wait_seq = [&](size_t i, const char * what) -> bool {
        uint32_t st = 0xFFFF;
        const bool ok = seqs[i] != 0 && s.wait(seqs[i], wait_us, &st);
        printf("[FCYCLE %s] %s (seq %llu, status 0x%x)\n", what, ok ? "RETIRED" : "STALLED",
               (unsigned long long) seqs[i], st);
        return ok;
    };

    if (!push(arm, q0) || !wait_seq(seqs.size() - 1, "arm")) {
        printf("[FCYCLE FAIL] arm CB\n");
        hlthunk_close(fd);
        return 1;
    }

    // --- the kernel, staged once -------------------------------------------
    char def_path[512];
    snprintf(def_path, sizeof(def_path), "%s/signal_gaudi2.o", GAUDI_KERNEL_ELF_DIR);
    const char * path = getenv("GAUDI_SIGNAL_TEXT");
    if (path == nullptr || path[0] == '\0') {
        path = access(def_path, R_OK) == 0 ? def_path : "kernels/signal_gaudi2.o";
    }
    FILE * f = path != nullptr ? fopen(path, "rb") : nullptr;
    if (f == nullptr) {
        printf("[FCYCLE FAIL] no kernel at %s\n", path != nullptr ? path : "(null)");
        hlthunk_close(fd);
        return 1;
    }
    std::vector<uint8_t> elf;
    {
        uint8_t chunk[4096];
        size_t  got;
        while ((got = fread(chunk, 1, sizeof(chunk), f)) > 0) {
            elf.insert(elf.end(), chunk, chunk + got);
        }
        fclose(f);
    }
    tpc_elf     tpc;
    std::string err;
    if (!load_tpc_elf(elf.data(), elf.size(), tpc, err)) {
        printf("[FCYCLE FAIL] %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[FCYCLE FAIL] hw_ip\n");
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t        sram = hw.sram_base_address;
    const uint64_t        k_va = sram + 0x00000, v_va = sram + 0x10000, c_va = sram + 0x20000;
    std::vector<uint32_t> val(1, 0x1234u), ctl(1, 0);
    if (!sram_write(fd, s, k_va, tpc.tpc_binary, tpc.tpc_binary_size, "kernel") ||
        !sram_write(fd, s, v_va, val.data(), sizeof(uint32_t), "value") ||
        !sram_write(fd, s, c_va, ctl.data(), sizeof(uint32_t), "control")) {
        printf("[FCYCLE FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }
    const auto launch = [&](const smsync::sm_id_range & so) -> cb::builder {
        tpc::desc d        = {};
        d.tensors[0]       = tpc::make_tensor_1d(v_va, 1, 4);
        d.tensors[1]       = tpc::make_tensor_1d(c_va, 1, 4);
        d.so.message       = 1;  // the engine writes this on retirement
        d.so.addr          = 0xFC100000u + (dcore < 4 ? dcore : 0u) * 0x200000u + so.sob * 4u;
        d.k.kernel_base_lo = (uint32_t) (k_va & 0xFFFFFFFFu);
        d.k.kernel_base_hi = (uint32_t) (k_va >> 32);
        d.k.tid[0][1]      = 1;
        d.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder t;
        tpc::build_program(t, d, k_va, nullptr, /*pulses*/ 0, /*exec_eng_barrier*/ true);
        return t;
    };

    // --- the cycle: each gate, then the OTHER gate's producer behind it -----
    // GAUDI_FCYCLE_ORDER=1 is the control: the same two gates and the same two
    // launches, submitted launches-first, so no wait points forward. It must
    // PASS, or the rung is broken rather than the placement.
    const bool    launch_first = env_u32("GAUDI_FCYCLE_ORDER", 0) != 0;
    cb::builder ga;
    ga.fence(0, /*dec*/ 0, /*target*/ 1);
    ga.nop();
    cb::builder gb;
    gb.fence(0, /*dec*/ 0, /*target*/ 1);
    gb.nop();

    size_t i_a = 0, i_b = 0;
    bool   ok_sub = true;
    if (launch_first) {
        ok_sub = push(launch(b), q1) && push(launch(a), q0);
        ok_sub = ok_sub && push(ga, q0) && push(gb, q1);
        i_a = seqs.size() - 2;
        i_b = seqs.size() - 1;
        printf("[FCYCLE] control: launches submitted BEFORE the gates (no forward wait)\n");
    } else {
        ok_sub = push(ga, q0) && push(gb, q1);
        // q1: L1 (writes S1, which releases gate A) goes behind gate B
        // q0: L0 (writes S0, which releases gate B) goes behind gate A
        ok_sub = ok_sub && push(launch(b), q1) && push(launch(a), q0);
        i_a = seqs.size() - 4;
        i_b = seqs.size() - 3;
        printf("[FCYCLE] gates and launches submitted: A(q0) waits S1, B(q1) waits S0; "
               "L1 behind B, L0 behind A; no dependency edge is cyclic\n");
    }
    if (!ok_sub) {
        printf("[FCYCLE FAIL] submit\n");
        hlthunk_close(fd);
        return 1;
    }

    const bool ok_a = wait_seq(i_a, "gate A");
    const bool ok_b = wait_seq(i_b, "gate B");
    uint32_t     sa = 0, sb = 0, ra = 0, rb = 0;
    gaudi_cfg_read(fd, smsync::sob_addr(dcore, a.sob), &sa);
    gaudi_cfg_read(fd, smsync::sob_addr(dcore, b.sob), &sb);
    gaudi_cfg_read(fd, fa, &ra);
    gaudi_cfg_read(fd, fb, &rb);
    printf("[FCYCLE] sob S0 0x%08x S1 0x%08x | fence(q0) 0x%08x fence(q1) 0x%08x\n", sa, sb, ra, rb);

    // disarm: an armed monitor firing into a released context resets the card
    cb::builder dis;
    dis.msg_long(smsync::mon_addr(dcore, a.mon, smsync::mon_reg::config), 0, cb::barrier::none);
    dis.msg_long(smsync::mon_addr(dcore, b.mon, smsync::mon_reg::config), 0, cb::barrier::none);
    dis.nop();
    push(dis, q0);
    hlthunk_close(fd);
    printf("[FCYCLE %s] a gate and an unrelated launch on one queue: %s\n",
           (ok_a && ok_b) ? "PASS" : "FAIL",
           (ok_a && ok_b) ? "no cycle (the placement is safe)"
                          : "the placement alone deadlocks");
    return (ok_a && ok_b) ? 0 : 1;
}

// ⑥⅞ signal_wait (S26, h73, 2026-11-06): is a DRIVER signal CS ordered after
// the engine?
//
// The vendor's dependency primitive is not a CB packet at all: Synapse calls
// hlthunk_signal_submission on the producing queue and hlthunk_wait_for_signal
// on the consuming one (physical_queues_manager.cpp:583 and :757; KMD flags
// HL_CS_FLAGS_SIGNAL 0x2 / HL_CS_FLAGS_WAIT 0x4). If that pair is engine-ordered
// it replaces the whole monitor/fence/publish carrier; if it is not, it is the
// V2 failure again (FINDINGS §27.23) and the route dies before a rewrite.
//
// Test: K launches on q0, each adding 1 to an SOB (desc.so.message 0x80000001),
// then signal on q0, wait on q1, then read the SOB. Ordered => exactly K.
// K=0 is the control (must still retire). No monitors, no fence, no CB wait.
int rung_signal_wait() {
    uint32_t env_u32(const char * name, uint32_t dflt);

    struct sw_wait_data {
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
    struct sw_wait_in {
        void *    chunks_restore;
        uint32_t  num_chunks_restore;
        uint64_t *hlthunk_wait_for_signal;
        uint32_t  num_wait_for_signal;
        uint32_t  flags;
    };
    struct sw_wait_out {
        uint64_t seq;
        uint32_t status;
    };
    struct sw_signal_in {
        void *   chunks_restore;
        uint32_t num_chunks_restore;
        uint32_t queue_index;
        uint32_t flags;
    };
    struct sw_signal_out {
        uint64_t seq;
        uint32_t status;
        uint32_t sob_base_addr_offset;
        uint16_t sob_count_before_submission;
    };
    using signal_pfn = int (*)(int, sw_signal_in *, sw_signal_out *);
    using wait_pfn   = int (*)(int, sw_wait_in *, sw_wait_out *);

    void * lib = dlopen("libhl-thunk.so", RTLD_NOW);
    if (lib == nullptr) {
        printf("[SW FAIL] dlopen libhl-thunk.so: %s\n", dlerror());
        return 1;
    }
    auto fp_signal = (signal_pfn) dlsym(lib, "hlthunk_signal_submission");
    auto fp_wait   = (wait_pfn) dlsym(lib, "hlthunk_wait_for_signal");
    if (fp_signal == nullptr || fp_wait == nullptr) {
        printf("[SW FAIL] dlsym: signal=%p wait=%p\n", (void *) fp_signal, (void *) fp_wait);
        return 1;
    }
    printf("[SW API] hlthunk_signal_submission %p, hlthunk_wait_for_signal %p\n", (void *) fp_signal,
           (void *) fp_wait);

    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[SW FAIL] no session\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);

    const uint32_t q0    = g_qid_override ? g_qid_override : gaudi2_tpc_qid(18);
    const uint32_t q1    = q0 + 4;
    const uint32_t dcore = gaudi2_qid_dcore(q0);
    const uint32_t k     = env_u32("GAUDI_SW_K", 200);

    smsync::sm_ids & id_pool = smsync::sm_ids::instance();
    if (!id_pool.ensure(fd, dcore, &s.hw_ip())) {
        printf("[SW FAIL] sm id pool dcore %u\n", dcore);
        return 1;
    }
    id_pool.acquire(dcore, 1);  // id 0 is the FW's
    const smsync::sm_id_range own = id_pool.acquire(dcore, 1);
    const uint32_t            sob = own.sob;

    const auto submit_wait = [&](const cb::builder & b, uint32_t qid) -> bool {
        hlthunk_session::cb_buffer cbs{};
        uint32_t                   pay = (uint32_t) b.bytes().size();
        if (!s.alloc_cb(cbs, pay)) {
            return false;
        }
        memcpy(cbs.host, b.bytes().data(), pay);
        const uint64_t seq = s.submit_group(&cbs, &pay, 1, qid);
        uint32_t       st  = 0xFFFF;
        const bool     ok  = seq != 0 && s.wait(seq, g_timeout_us, &st);
        s.free_cb(cbs);
        return ok;
    };

    cb::builder z;
    z.msg_long(smsync::sob_addr(dcore, sob), sm_objs::SOB_LONG_RESET, cb::barrier::none);
    z.msg_long(smsync::sob_addr(dcore, sob), 0, cb::barrier::none);
    z.nop();
    if (!submit_wait(z, q0)) {
        printf("[SW FAIL] SOB reset\n");
        hlthunk_close(fd);
        return 1;
    }

    // stage the signal kernel and build ONE launch CB that adds 1 to the SOB
    char def_path[512];
    snprintf(def_path, sizeof(def_path), "%s/signal_gaudi2.o", GAUDI_KERNEL_ELF_DIR);
    const char * path = getenv("GAUDI_SIGNAL_TEXT");
    if (path == nullptr || path[0] == '\0') {
        path = access(def_path, R_OK) == 0 ? def_path : "kernels/signal_gaudi2.o";
    }
    FILE * f = path != nullptr ? fopen(path, "rb") : nullptr;
    if (f == nullptr) {
        printf("[SW FAIL] no kernel at %s\n", path != nullptr ? path : "(null)");
        hlthunk_close(fd);
        return 1;
    }
    std::vector<uint8_t> elf;
    {
        uint8_t chunk[4096];
        size_t  got;
        while ((got = fread(chunk, 1, sizeof(chunk), f)) > 0) {
            elf.insert(elf.end(), chunk, chunk + got);
        }
        fclose(f);
    }
    tpc_elf     tpc;
    std::string err;
    if (!load_tpc_elf(elf.data(), elf.size(), tpc, err)) {
        printf("[SW FAIL] %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[SW FAIL] hw_ip\n");
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t        sram = hw.sram_base_address;
    const uint64_t        k_va = sram, v_va = sram + 0x10000, c_va = sram + 0x20000;
    std::vector<uint32_t> val(1, 0x1234u), ctl(1, 0);
    if (!sram_write(fd, s, k_va, tpc.tpc_binary, tpc.tpc_binary_size, "kernel") ||
        !sram_write(fd, s, v_va, val.data(), sizeof(uint32_t), "value") ||
        !sram_write(fd, s, c_va, ctl.data(), sizeof(uint32_t), "control")) {
        printf("[SW FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }
    tpc::desc d        = {};
    d.tensors[0]       = tpc::make_tensor_1d(v_va, 1, 4);
    d.tensors[1]       = tpc::make_tensor_1d(c_va, 1, 4);
    d.so.message       = 0x80000001u;  // add 1 on retirement (proven, §15)
    d.so.addr          = 0xFC100000u + (dcore < 4 ? dcore : 0u) * 0x200000u + sob * 4u;
    d.k.kernel_base_lo = (uint32_t) (k_va & 0xFFFFFFFFu);
    d.k.kernel_base_hi = (uint32_t) (k_va >> 32);
    d.k.tid[0][1]      = 1;
    d.k.kernel_config  = tpc::default_kernel_config(0);
    cb::builder launch;
    tpc::build_program(launch, d, k_va, nullptr, /*pulses*/ 0, /*exec_eng_barrier*/ true);

    std::vector<hlthunk_session::cb_buffer> held;
    std::vector<uint64_t>                   seqs;
    for (uint32_t i = 0; i < k; i++) {
        hlthunk_session::cb_buffer cbs{};
        uint32_t                   pay = (uint32_t) launch.bytes().size();
        if (!s.alloc_cb(cbs, pay)) {
            printf("[SW FAIL] launch cb %u\n", i);
            hlthunk_close(fd);
            return 1;
        }
        memcpy(cbs.host, launch.bytes().data(), pay);
        held.push_back(cbs);
        seqs.push_back(s.submit_group(&cbs, &pay, 1, q0));
        if (seqs.back() == 0) {
            printf("[SW FAIL] submit %u\n", i);
            hlthunk_close(fd);
            return 1;
        }
    }

    // the two driver calls under test
    sw_signal_in  sin{};
    sw_signal_out sout{};
    sin.queue_index = q0;
    const int rc_sig = fp_signal(fd, &sin, &sout);

    sw_wait_data wd{};
    sw_wait_in   win{};
    sw_wait_out  wout{};
    wd.signal_seq_arr = &sout.seq;
    wd.signal_seq_nr  = 1;
    wd.queue_index    = q1;
    win.hlthunk_wait_for_signal = (uint64_t *) &wd;
    win.num_wait_for_signal     = 1;
    const int rc_wait = rc_sig == 0 ? fp_wait(fd, &win, &wout) : -1;

    uint32_t st   = 0xFFFF;
    bool     ok_w = false;
    if (rc_wait == 0) {
        ok_w = s.wait(wout.seq, g_timeout_us, &st);
    }

    uint32_t sob_now = 0;
    gaudi_cfg_read(fd, smsync::sob_addr(dcore, sob), &sob_now);
    printf("[SW] K=%u signal rc=%d (seq %llu) wait rc=%d (seq %llu, %s, status 0x%x) -> sob %u\n", k,
           rc_sig, (unsigned long long) sout.seq, rc_wait, (unsigned long long) wout.seq,
           ok_w ? "retired" : "STALLED", st, sob_now);

    for (auto & c : held) {
        s.free_cb(c);
    }
    hlthunk_close(fd);
    const bool pass = (rc_sig == 0) && (rc_wait == 0) && ok_w && sob_now == k;
    printf("[SW %s] %s\n", pass ? "PASS" : "FAIL",
           pass ? "signal CS retires after the engine: ordered"
                : (sob_now < k ? "signal did NOT wait for the engine (V2 failure, §27.23)"
                               : "unexpected"));
    return pass ? 0 : 1;
}

int rung_so_signal() {
    char def_path[512];
    snprintf(def_path, sizeof(def_path), "%s/signal_gaudi2.o", GAUDI_KERNEL_ELF_DIR);
    const char * path = getenv("GAUDI_SIGNAL_TEXT");
    if (path == nullptr || path[0] == '\0') {
        path = access(def_path, R_OK) == 0 ? def_path : "kernels/signal_gaudi2.o";
    }
    FILE * f = path != nullptr ? fopen(path, "rb") : nullptr;
    if (f == nullptr) {
        printf("[SOSIG FAIL] cannot open %s (GAUDI_SIGNAL_TEXT)\n", path != nullptr ? path : "(null)");
        return 1;
    }
    std::vector<uint8_t> elf;
    {
        uint8_t chunk[4096];
        size_t  n;
        while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
            elf.insert(elf.end(), chunk, chunk + n);
        }
        fclose(f);
    }
    tpc_elf     tpc;
    std::string err;
    if (!load_tpc_elf(elf.data(), elf.size(), tpc, err)) {
        printf("[SOSIG FAIL] %s: %s\n", path, err.c_str());
        return 1;
    }

    const uint32_t qid   = g_qid_override ? g_qid_override : gaudi2_tpc_qid(18);  // dcore3/tpc0
    const uint32_t dcore = gaudi2_qid_dcore(qid);
    const int      fd    = open_device_retry();
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[SOSIG FAIL] open/attach\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[SOSIG FAIL] hw_ip\n");
        hlthunk_close(fd);
        return 1;
    }
    // The sync object the ENGINE writes on descriptor retirement: the vendor's
    // completion signal and what the launcher disables (desc.so.message = 0)
    // only to stop the 15-bit object overflowing at 32,768 launches.
    // desc.so.addr is the 32-bit QMAN SO offset from gaudi_so_addr(); the
    // absolute SM window it names is LAUNCH_SO_BASE | that offset
    // (0x1000007F_FC1006D8 == OBJS dcore0 + 0x6D8).
    constexpr uint64_t LAUNCH_SO_BASE = 0x1000007F00000000ull;
    const uint32_t     so_slot = gemv_env_u32("GAUDI_SOSIG_SLOT", 0) & 0x1FF;
    const uint32_t     so_off  = gaudi_so_addr(dcore, so_slot);
    const uint64_t     so_abs  = LAUNCH_SO_BASE | (uint64_t) so_off;
    constexpr uint32_t VALUE   = 0x600D600Du;
    printf("[SOSIG INFO] kernel %s .text %u B; qid %u dcore %u; launch SO %u off 0x%08x -> 0x%llx\n",
           tpc.kernel_name.c_str(), tpc.tpc_binary_size, qid, dcore, so_slot, so_off,
           (unsigned long long) so_abs);

    // SRAM layout: kernel .text, the value word, the control word
    const uint64_t sram   = hw.sram_base_address;
    const uint64_t k_va   = sram + 0x00000;
    const uint64_t v_va   = sram + 0x10000;
    const uint64_t c_va   = sram + 0x20000;
    std::vector<uint32_t> val(1, VALUE), ctl(1, 0);
    if (!sram_write(fd, s, k_va, tpc.tpc_binary, tpc.tpc_binary_size, "kernel") ||
        !sram_write(fd, s, v_va, val.data(), sizeof(uint32_t), "value") ||
        !sram_write(fd, s, c_va, ctl.data(), sizeof(uint32_t), "control")) {
        printf("[SOSIG FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    // CBs go through the session's device-memory allocator (the route every
    // other rung on qid 132 uses); only the kernel image and the two words
    // live in SRAM, where the DMA staging above already proved they land.
    const auto submit_cb = [&](const cb::builder & b, const char * tag) -> bool {
        hlthunk_session::cb_buffer cbs{};
        uint32_t                      pay = (uint32_t) b.bytes().size();
        if (!s.alloc_cb(cbs, pay)) {
            printf("[SOSIG FAIL] %s: CB alloc\n", tag);
            return false;
        }
        memcpy(cbs.host, b.bytes().data(), pay);
        const uint64_t seq = s.submit_group(&cbs, &pay, 1, qid);
        uint32_t       st  = 0xFFFF;
        const bool     ok  = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
        s.free_cb(cbs);
        printf("[SOSIG %s] %s (seq %llu status %u)\n", ok ? "PASS" : "FAIL", tag,
               (unsigned long long) seq, st);
        return ok;
    };

    // the SO must start at 0, or "the signal landed" cannot be told from "it was
    // already set" (two-word reset: drop the long-SO bit, then a plain 0)
    uint32_t so_before = 0;
    const bool rb_ok0  = gaudi_cfg_read(fd, so_abs, &so_before);
    cb::builder reset;
    reset.msg_long(so_abs, sm_objs::SOB_LONG_RESET, cb::barrier::none);
    reset.msg_long(so_abs, 0, cb::barrier::none);
    reset.nop();
    if (!submit_cb(reset, "SO reset chunk")) {
        hlthunk_close(fd);
        return 1;
    }
    uint32_t so_zero = 0;
    const bool rb_okz = gaudi_cfg_read(fd, so_abs, &so_zero);
    printf("[SOSIG INFO] SO 0x%llx before reset 0x%08x%s, after reset 0x%08x%s\n",
           (unsigned long long) so_abs, rb_ok0 ? so_before : 0, rb_ok0 ? "" : " [read failed]",
           rb_okz ? so_zero : 0, rb_okz ? "" : " [read failed]");

    // one launch: store `value` into `word`, signal the SO with `so_message`
    // (0 = do not write it, the launcher's setting; 0x80000001 = add 1)
    const auto launch = [&](uint64_t word_va, uint32_t so_message, const char * tag) -> bool {
        tpc::desc d    = {};
        d.tensors[0]   = tpc::make_tensor_1d(word_va, 1, 4);
        d.tensors[1]   = tpc::make_tensor_1d(v_va, 1, 4);
        d.so.message   = so_message;
        d.so.addr      = so_off;
        d.k.kernel_base_lo = (uint32_t) (k_va & 0xFFFFFFFFu);
        d.k.kernel_base_hi = (uint32_t) (k_va >> 32);
        d.k.tid[0][1]      = 1;
        d.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder b;
        tpc::build_program(b, d, k_va, nullptr, /*pulses*/ 0, /*exec_eng_barrier*/ true);
        return submit_cb(b, tag);
    };

    // control first: an unproven launch never gets to write the SM
    if (!launch(c_va, 0u, "control to SRAM (no SO write)")) {
        hlthunk_close(fd);
        return 1;
    }
    std::vector<uint32_t> back(1, 0);
    if (!sram_read(fd, s, c_va, back.data(), sizeof(uint32_t)) || back[0] != VALUE) {
        printf("[SOSIG FAIL] control word 0x%08x (want 0x%08x)\n", back[0], VALUE);
        hlthunk_close(fd);
        return 1;
    }
    uint32_t so_ctl = 0;
    const bool rb_okc = gaudi_cfg_read(fd, so_abs, &so_ctl);
    printf("[SOSIG INFO] SO after the message=0 launch: 0x%08x%s (must stay 0)\n",
           rb_okc ? so_ctl : 0, rb_okc ? "" : " [read failed]");

    // (b) THE CARRIER'S PUBLISH: the engine adds 1 to the SO when the launch
    // retires. If this lands, a producer needs no signal chunk and no in-kernel
    // store — its completion is already an SM event, and a monitor watching that
    // SOB turns it into the consumer's fence.
    if (!launch(c_va, 0x80000001u, "control to SRAM (SO +1)")) {
        hlthunk_close(fd);
        return 1;
    }
    uint32_t so_after = 0;
    const bool rb_oka = gaudi_cfg_read(fd, so_abs, &so_after);
    const bool so_inc_ok = rb_oka && so_after == 1;
    printf("[SOSIG VERDICT] engine completion signal: SO 0x%llx 0x%08x -> 0x%08x%s :: %s\n",
           (unsigned long long) so_abs, rb_okc ? so_ctl : 0, rb_oka ? so_after : 0,
           rb_oka ? "" : " [read failed]",
           !rb_oka ? "READBACK DENIED"
                   : (so_inc_ok ? "THE ENGINE INCREMENTS AN SOB ON RETIREMENT"
                                : "NO COMPLETION SIGNAL"));

    // (c) the message encoding. 0x80000001 adds 1; if the low bits are a VALUE
    // and bit 31 selects add-vs-write, then `so.message = seq` writes the
    // pass sequence — which is the carrier's ideal: no per-pass reset, no
    // counting, no arm-versus-reset race, and a stale value is always < seq.
    // Arm A writes 0x1234; arm B then adds 1 (0x1235) if both semantics hold.
    uint32_t so_w = 0, so_w1 = 0;
    reset.msg_long(so_abs, sm_objs::SOB_LONG_RESET, cb::barrier::none);
    reset.msg_long(so_abs, 0, cb::barrier::none);
    const bool w_ok = submit_cb(reset, "SO reset for the write arm") &&
                      launch(c_va, 0x00001234u, "control to SRAM (SO = 0x1234)") &&
                      gaudi_cfg_read(fd, so_abs, &so_w);
    const bool w1_ok = w_ok && launch(c_va, 0x80000001u, "control to SRAM (SO +1 after write)") &&
                       gaudi_cfg_read(fd, so_abs, &so_w1);
    printf("[SOSIG VERDICT] SO message encoding: write(0x1234) -> 0x%08x%s; then add-1 -> 0x%08x%s :: %s\n",
           w_ok ? so_w : 0, w_ok ? "" : " [failed]", w1_ok ? so_w1 : 0, w1_ok ? "" : " [failed]",
           (w_ok && w1_ok && so_w == 0x1234u) ? "WRITE-VALUE WORKS (bit31 = add)"
           : (w_ok && so_w == 1u)              ? "message IS ONLY an add counter (0x1234 read as 1)"
                                               : "INCONCLUSIVE");

    // (d) level or edge at ARM time? The carrier arms monitors while producer
    // chunks are already in flight, so a monitor that only fires on a *later*
    // write would miss a producer that retired first. Arm on an SOB that
    // already satisfies the threshold and watch a memory payload: fire =>
    // arming compares the current value, and the carrier keeps the existing
    // submission order; silent => it is edge-triggered and every arm must
    // precede every producer chunk (a pass-wide pre-pass).
    bool level_ok = false;
    {
        const uint32_t sob_idx = (uint32_t) (0x6D8 / 4) + so_slot;
        smsync::sm_ids & pool  = smsync::sm_ids::instance();
        hlthunk_session::cb_buffer obs_cb{};
        if (pool.ensure(fd, dcore, &s.hw_ip()) && s.alloc_cb(obs_cb, 64)) {
            memset(obs_cb.host, 0, 64);
            volatile uint32_t * obs = (volatile uint32_t *) obs_cb.host;
            constexpr uint32_t MAGIC = 0x4C56454Cu;  // 'LEVEL'
            const smsync::sm_id_range ids = pool.acquire(dcore, 1);
            cb::builder setup;
            setup.msg_long(so_abs, sm_objs::SOB_LONG_RESET, cb::barrier::none);
            setup.msg_long(so_abs, 5, cb::barrier::none);  // already past the threshold
            smsync::monitor_desc m{};
            m.dcore        = dcore;
            m.mon_id       = ids.mon;
            m.config       = sm_objs::mon_config_word(false, false, 0, true);
            m.payload_addr = obs_cb.device_va;
            m.payload_data = MAGIC;
            smsync::emit_monitor(setup, m);
            setup.msg_long(smsync::mon_addr(dcore, ids.mon, smsync::mon_reg::arm),
                           sm_objs::mon_arm_for_sob(sob_idx, 3, /*equal*/ false), cb::barrier::none);
            if (submit_cb(setup, "level-trigger arm (SOB=5, arm >=3)")) {
                for (int i = 0; i < 400 && *obs != MAGIC; i++) {
                    usleep(50);
                }
                level_ok = *obs == MAGIC;
            }
            cb::builder dis;
            dis.msg_long(smsync::mon_addr(dcore, ids.mon, smsync::mon_reg::config), 0,
                         cb::barrier::none);
            submit_cb(dis, "disarm");
            s.free_cb(obs_cb);
        }
        printf("[SOSIG VERDICT] arm on an already-satisfied SOB: %s :: %s\n",
               level_ok ? "FIRED" : "silent",
               level_ok ? "LEVEL-TRIGGERED (order-tolerant arming)"
                        : "EDGE-TRIGGERED (arms must precede every producer chunk)");
    }

    // (e) THE UNTESTED COMBINATION: does a monitor fire on an ENGINE-written
    // SOB? Every monitor proof so far observed either another monitor's LBW
    // write or a msg_long write; the carrier's producer is the TPC descriptor's
    // completion write, which may land in the object (host reads see it) without
    // feeding the monitor comparator. Arm on a zeroed SO, then let a launch
    // write it, and watch the monitor's memory payload.
    {
        const uint32_t sob_idx = (uint32_t) (0x6D8 / 4) + 2u * so_slot;
        smsync::sm_ids & pool  = smsync::sm_ids::instance();
        hlthunk_session::cb_buffer obs_cb{};
        bool engine_fired = false;
        if (pool.ensure(fd, dcore, &s.hw_ip()) && s.alloc_cb(obs_cb, 64)) {
            memset(obs_cb.host, 0, 64);
            volatile uint32_t * obs = (volatile uint32_t *) obs_cb.host;
            constexpr uint32_t MAGIC = 0x454E4749u;  // 'ENGI'
            const smsync::sm_id_range ids = pool.acquire(dcore, 1);
            reset.msg_long(so_abs, sm_objs::SOB_LONG_RESET, cb::barrier::none);
            reset.msg_long(so_abs, 0, cb::barrier::none);
            cb::builder setup = reset;
            smsync::monitor_desc m{};
            m.dcore        = dcore;
            m.mon_id       = ids.mon;
            m.config       = sm_objs::mon_config_word(false, false, 0, true);
            m.payload_addr = obs_cb.device_va;
            m.payload_data = MAGIC;
            smsync::emit_monitor(setup, m);
            setup.msg_long(smsync::mon_addr(dcore, ids.mon, smsync::mon_reg::arm),
                           sm_objs::mon_arm_for_sob(sob_idx, 7, /*equal*/ true), cb::barrier::none);
            if (submit_cb(setup, "arm on the engine's SO (zeroed)") &&
                launch(c_va, 7u, "control to SRAM (SO = 7)")) {
                // EDGE ONLY: no re-arm. If this is silent while the next
                // (level) arm fires, an engine SO write does not wake the
                // comparator — only an LBW write does — and the carrier needs
                // its publisher to be an LBW action, not the descriptor.
                for (int i = 0; i < 200 && *obs != MAGIC; i++) {
                    usleep(50);
                }
                engine_fired = *obs == MAGIC;
                bool level_after = false;
                if (!engine_fired && submit_cb(setup, "level re-arm after the engine write")) {
                    for (int i = 0; i < 200 && *obs != MAGIC; i++) {
                        usleep(50);
                    }
                    level_after = *obs == MAGIC;
                }
                printf("[SOSIG VERDICT] engine write as an EDGE: %s; as a LEVEL: %s\n",
                       engine_fired ? "fires" : "silent", level_after ? "fires" : "silent");
            }
            cb::builder dis;
            dis.msg_long(smsync::mon_addr(dcore, ids.mon, smsync::mon_reg::config), 0,
                         cb::barrier::none);
            submit_cb(dis, "disarm");
            s.free_cb(obs_cb);
        }
        printf("[SOSIG VERDICT] monitor on an ENGINE-written SO: %s :: %s\n",
               engine_fired ? "FIRED" : "silent",
               engine_fired ? "engine writes feed the comparator"
                            : "ENGINE WRITES ARE INVISIBLE TO MONITORS");
    }

    // (a) the kernel-store route, kept because it was measured first and its
    // negative is the reason (b) matters: a TPC global store to the SM window
    // is dropped without a fault, so the h29 prologue cannot publish there.
    bool store_ok = false;
    if (getenv("GAUDI_SOSIG_STORE") != nullptr && atoi(getenv("GAUDI_SOSIG_STORE")) != 0) {
        if (!launch(so_abs, 0u, "store to SOB (kernel)")) {
            hlthunk_close(fd);
            return 1;
        }
        uint32_t so_store = 0;
        const bool rb_oks = gaudi_cfg_read(fd, so_abs, &so_store);
        store_ok = rb_oks && so_store == VALUE;
        printf("[SOSIG VERDICT] TPC store to the SOB: 0x%08x :: %s\n", rb_oks ? so_store : 0,
               store_ok ? "REACHES THE SM" : "DROPPED (no fault)");
    }
    hlthunk_close(fd);
    // the decisive arms: the engine signals on retirement, and a monitor armed
    // past the threshold still fires (which is what lets the carrier keep the
    // existing submission order).
    return (so_inc_ok && level_ok) ? 0 : 1;
}

// ⑧ so_read — print cfg words, nothing else. Used to look at what a previous
// process left in an SM register (e.g. the ordering SOBs a failed carrier pass
// wrote, or did not write), without re-running it.
int rung_so_read() {
    const char * a = getenv("GAUDI_SO_READ_ADDR");
    if (a == nullptr || a[0] == '\0') {
        printf("[SOREAD FAIL] GAUDI_SO_READ_ADDR=<hex> [GAUDI_SO_READ_WORDS=n]\n");
        return 1;
    }
    const uint64_t addr = strtoull(a, nullptr, 0);
    uint32_t       words = 1;
    if (const char * w = getenv("GAUDI_SO_READ_WORDS"); w != nullptr && w[0] != '\0') {
        words = (uint32_t) strtoul(w, nullptr, 0);
    }
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[SOREAD FAIL] open\n");
        return 1;
    }
    int rc = 0;
    for (uint32_t i = 0; i < words; i++) {
        uint32_t   v  = 0;
        const bool ok = gaudi_cfg_read(fd, addr + 4ull * i, &v);
        printf("[SOREAD] 0x%llx = 0x%08x%s\n", (unsigned long long) (addr + 4ull * i), ok ? v : 0,
               ok ? "" : " [read failed]");
        rc |= ok ? 0 : 1;
    }
    hlthunk_close(fd);
    return rc;
}

// ── h247: the probe body registry ─────────────────────────────────────────
// probe_bodies.def is the single source of truth for body alias -> kernel
// name -> fixture -> attributes. The dispatch below reads this table instead
// of hand-written alias branches, and
// docker-gaudi/tools/probe_registry_check.py parses the same file. Add a body
// by adding a row there, not by extending an if-chain.
enum probe_fixture {
    PF_GEMV_PROBE = 0,  // rung_gemv_probe: ELF basename == alias
    PF_GEMV,            // rung_gemv_perf + spmu_gemv_fixture_open
    PF_SPMU_Q4X,
    PF_Q4X_VARIANT,     // kernel-name variants: the plane attributes only
    PF_SPMU_Q6K,
    PF_Q8_PERF,
    PF_SPMU_Q8,
    PF_SPMU_MX,
    PF_FA_KV,
    PF_SPMU_FA,
    PF_GDN,
    PF_STREAM,
};
enum probe_flag {
    PB_STREAM       = 1u << 0,
    PB_LANES        = 1u << 1,
    PB_WIDE         = 1u << 2,
    PB_HALFW        = 1u << 3,
    PB_F16          = 1u << 4,
    PB_ACC16        = 1u << 5,
    PB_BLK128       = 1u << 6,
    PB_SPLIT1       = 1u << 7,
    PB_NAMED_KERNEL = 1u << 8,
};
enum probe_ref { PR_NONE = 0, PR_KROW, PR_ROW, PR_KDIM, PR_WSEL, PR_LDDUMP, PR_FLAT };
struct probe_body_row {
    const char * alias;
    const char * kernel;
    int          fixture;
    unsigned     flags;
    int          ref;
    int          kind;
    unsigned     rows;
};
struct probe_knob_row {
    const char * name;
    unsigned     flags;
};
#define PROBE_BODY(a, k, f, fl, r, ki, rw) { #a, k, f, fl, r, ki, rw },
#define PROBE_KNOB(n, fl)
static const probe_body_row k_probe_bodies[] = {
#include "probe_bodies.def"
};
#undef PROBE_BODY
#undef PROBE_KNOB
#define PROBE_BODY(a, k, f, fl, r, ki, rw)
#define PROBE_KNOB(n, fl) { #n, fl },
static const probe_knob_row k_probe_knobs[] = {
#include "probe_bodies.def"
};
#undef PROBE_BODY
#undef PROBE_KNOB

static const probe_body_row * probe_body_by_alias(int fixture, const char * alias) {
    for (const auto & r : k_probe_bodies) {
        if (r.fixture == fixture && strcmp(r.alias, alias) == 0) {
            return &r;
        }
    }
    return nullptr;
}

static const probe_body_row * probe_body_by_kernel(const char * kernel) {
    for (const auto & r : k_probe_bodies) {
        if (strcmp(r.kernel, kernel) == 0) {
            return &r;
        }
    }
    return nullptr;
}

// named default of a fixture (the "lanes" row, else the "f32" row)
static const char * probe_body_default(int fixture) {
    const probe_body_row * r = probe_body_by_alias(fixture, "lanes");
    if (r == nullptr) {
        r = probe_body_by_alias(fixture, "f32");
    }
    return r != nullptr ? r->kernel : nullptr;
}

// the default kernel of a q4_K family (kind 0 = q4_0 lanes, 1 = q4_K, 2 = q5_K)
static const char * probe_q4x_default_kernel(int kind) {
    for (const auto & r : k_probe_bodies) {
        if (r.fixture == PF_SPMU_Q4X && r.kind == kind && (r.flags & PB_NAMED_KERNEL) == 0) {
            return r.kernel;
        }
    }
    return nullptr;
}

static bool probe_knob_has_flag(const char * name, unsigned flag) {
    for (const auto & k : k_probe_knobs) {
        if (strcmp(k.name, name) == 0) {
            return (k.flags & flag) != 0;
        }
    }
    return false;
}

int rung_gemv_probe() {
    const uint32_t k = gemv_env_u32("GAUDI_GEMV_K", 256);
    const uint32_t n = gemv_env_u32("GAUDI_GEMV_N", 16);
    const char *   kernel = getenv("GAUDI_GEMV_KERNEL");
    if (kernel == nullptr || kernel[0] == '\0') {
        kernel = "gemv_f32";
    }
    if (k == 0 || n == 0 || k > (1u << 22) || n > (1u << 22)) {
        printf("[GEMV FAIL] bad GAUDI_GEMV_K %u / GAUDI_GEMV_N %u\n", k, n);
        return 1;
    }
    // expected value per row for each probe kernel (all integer-exact in f32:
    // gemv_row/gemv_kdim store ints; gemv_f32 sums k ones * row). The accepted
    // aliases and their reference are the registry's PF_GEMV_PROBE rows.
    const probe_body_row * body = probe_body_by_alias(PF_GEMV_PROBE, kernel);
    if (body == nullptr) {
        printf("[GEMV FAIL] unknown GAUDI_GEMV_KERNEL '%s'\n", kernel);
        return 1;
    }
    float (*want)(uint32_t, uint32_t) = [](uint32_t kk, uint32_t row) { return (float) (kk * row); };
    switch (body->ref) {
        case PR_ROW:    want = [](uint32_t, uint32_t row) { return (float) row; }; break;
        case PR_KDIM:   want = [](uint32_t kk, uint32_t) { return (float) kk; }; break;
        case PR_WSEL:
            // single 64-lane load at {0,row}: w[k,row]=row for all k => 64*row
            want = [](uint32_t, uint32_t row) { return (float) (64 * row); };
            break;
        case PR_LDDUMP: break;  // lane dump: checked element-wise against the staged weight below
        case PR_FLAT:   break;  // flat weight view: same reference math as gemv_f32
        default:        break;  // PR_KROW
    }

    // kernel ELF: GAUDI_TPC_TEXT wins, then the build tree, then ./kernels/
    char   def_path[512];
    snprintf(def_path, sizeof(def_path), "%s/%s_gaudi2.o", GAUDI_KERNEL_ELF_DIR, kernel);
    const char * path = getenv("GAUDI_TPC_TEXT");
    if (path == nullptr || path[0] == '\0') {
        path = access(def_path, R_OK) == 0 ? def_path : nullptr;
        if (path == nullptr) {
            char rel[256];
            snprintf(rel, sizeof(rel), "kernels/%s_gaudi2.o", kernel);
            if (access(rel, R_OK) == 0) {
                path = rel;
            }
        }
    }
    if (path == nullptr || path[0] == '\0') {
        printf("[GEMV FAIL] no ELF for kernel '%s' (set GAUDI_TPC_TEXT)\n", kernel);
        return 1;
    }
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        printf("[GEMV FAIL] cannot open %s\n", path);
        return 1;
    }
    std::vector<uint8_t> elf;
    {
        uint8_t chunk[4096];
        size_t  got;
        while ((got = fread(chunk, 1, sizeof(chunk), f)) > 0) {
            elf.insert(elf.end(), chunk, chunk + got);
        }
        fclose(f);
    }
    tpc_elf     tpc;
    std::string err;
    if (!load_tpc_elf(elf.data(), elf.size(), tpc, err)) {
        printf("[GEMV FAIL] %s: %s\n", path, err.c_str());
        return 1;
    }

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[GEMV FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[GEMV FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);

    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[GEMV FAIL] hw_ip\n");
        hlthunk_close(fd);
        return 1;
    }

    // DRAM tensors in the backend layout; the CB rides in SRAM like tpc_launch.
    // GAUDI_GEMV_SRAM=1 puts every operand in SRAM instead — the memory class the
    // HCK test core's known-good launch uses (a tile-addressing difference
    // between the two is the last open variable, §27).
    uint64_t              k_va = 0, x_va = 0, w_va = 0, o_va = 0;
    const bool     lddump  = body->ref == PR_LDDUMP;
    const uint64_t o_elems = lddump ? (uint64_t) n * 64 : n;
    const uint64_t        sizes[4] = { tpc.tpc_binary_size, (uint64_t) k * 4,
                                (uint64_t) k * n * 4, o_elems * 4 };
    uint64_t *            vas[4]   = { &k_va, &x_va, &w_va, &o_va };
    std::vector<uint64_t> handles;  // leaked with the process (bring-up rung)
    const bool            sram_mode = gemv_env_u32("GAUDI_GEMV_SRAM", 0) != 0;
    if (sram_mode) {
        uint64_t off = 0x200000;  // leave the low SRAM region to the CB
        for (int i = 0; i < 4; i++) {
            off            = (off + 0xFFFF) & ~(uint64_t) 0xFFFF;
            *vas[i]        = hw.sram_base_address + off;
            off           += sizes[i];
        }
    } else {
    for (int i = 0; i < 4; i++) {
        const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
        const uint64_t v = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
        if (v == 0) {
            printf("[GEMV FAIL] DRAM alloc %d (alloc failed with free memory = aborted CS)\n", i);
            hlthunk_close(fd);
            return 1;
        }
        handles.push_back(h);
        *vas[i] = v;
    }
    }
    const uint64_t sram_cb = hw.sram_base_address + 0x100000;
    printf("[GEMV INFO] kernel %s (%u B .text) K=%u N=%u: x 0x%llx w 0x%llx o 0x%llx\n", kernel,
           tpc.tpc_binary_size, k, n, (unsigned long long) x_va, (unsigned long long) w_va,
           (unsigned long long) o_va);

    // x = 1, w[k,row] = row ({K,N} FCD-first) — or, with GAUDI_GEMV_WMODE=2,
    // w[k,row] = 1000*(k+1) + row so any addressing error decodes from the sum
    const bool w_unique = gemv_env_u32("GAUDI_GEMV_WMODE", 0) == 2;
    std::vector<float> x(k, 1.0f), w((size_t) k * n), out((size_t) o_elems, -12345.0f);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t kk = 0; kk < k; kk++) {
            // FCD-first: k is the fastest dimension — element (k,row) is at
            // flat row*K + k (the layout the {K,N} descriptor declares)
            w[(size_t) row * k + kk] = w_unique ? (float) (1000 * (kk + 1) + row) : (float) row;
        }
    }
    if (w_unique) {
        want = [](uint32_t kk, uint32_t row) {
            return (float) (1000 * (kk * (kk + 1) / 2) + kk * row);
        };
    }

    // descriptors mirror gaudi-ops: activation {K}, weight {K,N} with the
    // backend's logical-rank trim (N=1 goes out 1-D — the H1 A/B), output {N};
    // index space dim0 = N work items
    tpc::desc d = {};
    d.tensors[0] = tpc::make_tensor_1d(x_va, k, 4);
    {
        uint32_t w_dims[5] = {k, n, 0, 0, 0};
        int      rank      = 1;
        for (int i = 1; i < 5; i++) {
            if (w_dims[i] > 1) {
                rank = i + 1;
            }
        }
        for (int i = rank; i < 5; i++) {
            w_dims[i] = 0;
        }
        if (body->ref == PR_FLAT) {
            d.tensors[1] = tpc::make_tensor_1d(w_va, (uint64_t) k * n, 4);
        } else {
            d.tensors[1] = tpc::make_tensor(w_va, w_dims, 4);
        }
    }
    d.tensors[2] = tpc::make_tensor_1d(o_va, o_elems, 4);
    d.so.message       = 0x80000001u;
    d.so.addr          = 0xFC1006D8u;
    d.k.kernel_base_lo = (uint32_t) (k_va & 0xFFFFFFFFu);
    d.k.kernel_base_hi = (uint32_t) (k_va >> 32);
    d.k.tid[0][1]      = n;  // one work item per output row
    d.k.kernel_config  = tpc::default_kernel_config(0);
    d.k.kernel_id      = 0;

    // GAUDI_GEMV_REFDESC=1 — adopt every convention the HCK test core's
    // known-good descriptor uses (§27 capture): a declared rank of at least 2,
    // dims beyond the rank are (size 1, stride 0), every tid dim is (0,1),
    // kernel_config 0x01060883 (small_vlm + 32 SRFs) and kernel_id 0xab.
    if (getenv("GAUDI_GEMV_REFDESC") != nullptr) {
        auto refify = [](tpc::tensor_desc t) {
            uint32_t rank = 0;
            for (int i = 0; i < 5; i++) {
                if ((t.config >> (8 + i)) & 1u) {
                    rank = (uint32_t) i + 1;
                }
            }
            if (rank < 2) {  // the test core declares a least a 2-D tensor
                t.dim[1][0] = 1;
                t.dim[1][1] = rank == 1 ? t.dim[0][0] : 0;
                rank        = 2;
                t.config    = (t.config & ~(0x1Fu << 8)) | (0x3u << 8) | (1u << 16);
            }
            for (uint32_t i = rank; i < 5; i++) {
                t.dim[i][0] = 1;
                t.dim[i][1] = 0;
            }
            return t;
        };
        for (int i = 0; i < 3; i++) {
            d.tensors[i] = refify(d.tensors[i]);
        }
        for (int i = 1; i < 5; i++) {
            d.k.tid[i][0] = 0;
            d.k.tid[i][1] = 1;
        }
        d.k.kernel_config = 0x01060883u;
        d.k.kernel_id     = 0xABu;
    }
    // GAUDI_GEMV_TID_HALF=1: the reference descriptor's tid0 is n/2 for f32
    // (K128N4 capture: tid0=2 with n=4) — VLM packs two points per work item
    if (getenv("GAUDI_GEMV_TID_HALF") != nullptr) {
        d.k.tid[0][1] = (n + 1) / 2;
    }
    printf("%s", tpc::desc_dump(d, 3, kernel).c_str());

    cb::builder p;
    // §27: reduction kernels read the TPC function tables — stage them if the
    // artifact sits next to the kernel ELF (same layout as the launcher)
    uint64_t          lut_vas[4] = {0, 0, 0, 0};
    const std::string kdir       = [&] {
        std::string d = path;
        const auto  slash = d.find_last_of('/');
        return slash == std::string::npos ? std::string(".") : d.substr(0, slash);
    }();
    if (stage_func_luts(s, kdir, lut_vas) == 0 && getenv("GGML_GAUDI_REQUIRE_LUTS") != nullptr) {
        printf("[GEMV FAIL] no TPC LUT artifact in %s\n", kdir.c_str());
        hlthunk_close(fd);
        return 1;
    }
    tpc::build_program(p, d, k_va, lut_vas[0] != 0 ? lut_vas : nullptr, /*pulses*/ 0,
                       /*exec_eb*/ true);
    p.align_to(64);
    const uint32_t cb_size = (uint32_t) p.bytes().size();
    if (g_dump) {
        dump_cb("gemv_probe", p.bytes().data(), cb_size);
    }

    if (!(sram_write(fd, s, k_va, tpc.tpc_binary, tpc.tpc_binary_size, "kernel") &&
          sram_write(fd, s, x_va, x.data(), x.size() * sizeof(float), "x") &&
          sram_write(fd, s, w_va, w.data(), w.size() * sizeof(float), "w") &&
          sram_write(fd, s, o_va, out.data(), out.size() * sizeof(float), "out"))) {
        printf("[GEMV FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    {
        // staging sanity: read back the first and a middle weight element
        std::vector<float> wchk(2, -1.0f);
        if (!sram_read(fd, s, w_va, wchk.data(), 1 * sizeof(float)) ||
            !sram_read(fd, s, w_va + (uint64_t) (k * n / 2) * 4, wchk.data() + 1, sizeof(float))) {
            printf("[GEMV FAIL] weight readback\n");
            hlthunk_close(fd);
            return 1;
        }
        printf("[GEMV INFO] staged w[0]=%.1f w[mid]=%.1f (first=%.1f mid=%.1f)\n", wchk[0], wchk[1],
               w[0], w[(size_t) k * n / 2]);
    }

    // GAUDI_GEMV_SPLIT=<n> partitions dim0 over n TPCs of dcore0 the way the
    // HCK test core does (DivideIndexSpace: one launch per TPC, each with
    // tid0 = rows/n and tid_base = its slice start; captured K128N4 used 2).
    const uint32_t parts = gemv_env_u32("GAUDI_GEMV_SPLIT", 1);
    bool           ok    = true;
    for (uint32_t part = 0; part < parts && ok; part++) {
        const uint32_t rows  = (n + parts - 1) / parts;
        const uint32_t base  = part * rows;
        const uint32_t size  = base + rows > n ? n - base : rows;
        if (size == 0) {
            continue;
        }
        d.k.tid[0][0] = base;
        d.k.tid[0][1] = size;

        cb::builder pp;
        tpc::build_program(pp, d, k_va, lut_vas[0] != 0 ? lut_vas : nullptr,
                           gemv_env_u32("GAUDI_GEMV_PULSES", 0), /*exec_eb*/ true);
        pp.align_to(64);
        const uint32_t cb_sz = (uint32_t) pp.bytes().size();
        const uint64_t slot  = sram_cb + (uint64_t) part * 0x2000;
        if (!sram_write(fd, s, slot, pp.bytes().data(), cb_sz, "cb")) {
            ok = false;
            break;
        }
        const uint32_t q = (g_qid_override ? g_qid_override : 20u) + part * 4u;  // TPC0,1,2,...
        const uint64_t seq = s.submit_at(slot, cb_sz, q);
        uint32_t       st  = 0;
        ok = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
        printf("[GEMV %s] launch qid %u tid0=(%u,%u) (seq %llu, status %u)\n", ok ? "PASS" : "FAIL", q,
               base, size, (unsigned long long) seq, st);
    }
    (void) cb_size;
    if (!ok) {
        hlthunk_close(fd);
        return 1;
    }

    usleep((useconds_t) gemv_env_u32("GAUDI_GEMV_SLEEP", 100) * 1000);
    if (lddump) {
        std::vector<float> lanes((size_t) o_elems, 0.0f);
        if (!sram_read(fd, s, o_va, lanes.data(), lanes.size() * sizeof(float))) {
            printf("[GEMV FAIL] lane readback\n");
            hlthunk_close(fd);
            return 1;
        }
        for (uint32_t row = 0; row < n && row < 2; row++) {
            printf("[GEMV INFO] row %u lanes:", row);
            for (int j = 0; j < 16; j++) {
                printf(" %g", lanes[(size_t) row * 64 + j]);
            }
            printf("  | weight elements:");
            for (int j = 0; j < 16; j++) {
                printf(" %g", w[(size_t) row * k + j]);
            }
            printf("\n");
        }
        hlthunk_close(fd);
        return 0;
    }
    std::vector<float> got((size_t) o_elems, 0.0f);
    if (!sram_read(fd, s, o_va, got.data(), got.size() * sizeof(float))) {
        printf("[GEMV FAIL] readback\n");
        hlthunk_close(fd);
        return 1;
    }

    uint32_t bad = 0;
    for (uint32_t row = 0; row < n; row++) {
        const float ref = want(k, row);
        if (got[row] != ref && bad < 8) {
            printf("[GEMV INFO] out[%u] = %.6f (want %.6f)\n", row, got[row], ref);
        }
        bad += got[row] != ref;
    }
    printf("[GEMV %s] %s K=%u N=%u: %u/%u rows wrong\n", bad == 0 ? "PASS" : "FAIL", kernel, k, n,
           bad, n);
    hlthunk_close(fd);
    return bad == 0 ? 0 : 1;
}

// ⓜ gemv_perf — H4 Phase 0 (protential-optimization T1/T2): chrono the real
// backend launcher.
//
// The production hlthunk launch path — kernel_loader (ELF + LUT arena), SRAM
// slot staging, GGML_GAUDI_TPC_PARTS fan-out, one CS per partition, per-part
// wait — around deterministic DRAM tensors (x = 1, w[k,row] = row). Warmup,
// then timed runs; reports the median us/run with GB/s (weight bytes / t) and
// GFLOPS so every H4 perf claim reads from one instrument. One warm launch is
// spot-checked against the CPU reference (gemv_f32: out[row] = K*row;
// gemv_stream: every lane = (K/64)*row) — a broken kernel must not post a
// number.
//
//   GAUDI_GEMV_K       K (default 14336; 4096 = the acceptance shape)
//   GAUDI_GEMV_N       N output rows (default 4096)
//   GAUDI_GEMV_RUNS    timed runs (default 30)
//   GAUDI_GEMV_WARMUP  warmup runs before timing (default 5)
//   GAUDI_GEMV_KERNEL  gemv_f32 (default) | gemv_stream (the T2 ceiling
//                      probe: full-row streaming through one MAC chain, no
//                      cross-lane reduce — no LUT dependency; output is
//                      N*64 floats, one accumulator vector per row)
//   GGML_GAUDI_TPC_PARTS  launcher fan-out (default 6 = dcore0)

// ⓜ pdma_bw — M1/M2 precondition probe (h4-oracle-notes §10,
// gaudi-dma-exploration.md). The TPC→HBM read path plateaus at ~500 GB/s
// (20 % of 2.45 TB/s) for every kernel shape and TPC count, so tiling the
// weights through per-TPC SRAM (catalogue M1/M2) only pays if the DMA engines
// stream faster than the TPCs can read. This measures exactly that: LIN_DMA
// over a weight-sized payload, one CS carrying the whole stream (one submit,
// one wait), one warm copy paying first-touch page faults.
//
// Gaudi2 topology (driver gaudi2.c:1866, uapi enum, and the vendor hl-thunk
// tests' own `gaudi2_pdma_get_max_ch_id` which returns 0 "Gaudi2's PDMA
// supports streams rather than channels"): TWO PDMA QMANs, one per DMA core,
// four streams each. UAPI qids 0-3 = PDMA_0_0..3 (QMAN ARC0) and 4-7 =
// PDMA_1_0..3 (ARC1); qids >= 8 are the EDMA block, and a PDMA-format CB
// submitted there faults the device. `pdma_user_owned_ch_mask` is a G3-only
// property (the G2 driver never writes it) — printed for information, NEVER
// used to clamp here.
//
//   GAUDI_PDMA_MB        payload MiB (default 235 ≈ a k=14336 weight matrix)
//   GAUDI_PDMA_CHUNK_KB  LIN_DMA packet KiB (default 64 — the proven-safe size)
//   GAUDI_PDMA_QIDS      comma list of PDMA qids 0-7 to spread the payload
//                        over (default: the legacy stream path below).
//                        qids >= 8 are refused: 8/12 are EDMA, not PDMA.
//                        With GAUDI_PDMA_ENGINE=edma this knob instead selects
//                        among the 8 EDMA qids (8/12/48/52/84/88/120/124).
//   GAUDI_PDMA_ENGINES   N > 0 = one stream per PDMA QMAN (qids 0, 4, ...) —
//                        the only genuine scaling axis in the hardware
//   GAUDI_PDMA_STREAMS   N = the first N PDMA streams (qids 0..N-1): tests
//                        whether streams inside one QMAN scale at all
//   GAUDI_PDMA_CHANNELS  legacy alias for GAUDI_PDMA_STREAMS (default 1)
//   GAUDI_PDMA_DST       dram (default) | sram: copy into the SRAM window
//                        instead of a second DRAM buffer. This is the M2
//                        transport number — a DRAM→SRAM copy has half the
//                        D2D DRAM traffic and is the only direction a tiling
//                        design would use. Requires MB <= sram_size - 0x1000;
//                        first 4 KiB read back and compared.
//   GAUDI_PDMA_CB        mapped (default) | dram: stage the CB into device
//                        DRAM (via the PDMA host→device path) instead of the
//                        host-mapped CB `alloc_cb` returns. This is the P5a
//                        explanation test for h4's EDMA RAZWI (host-map window
//                        0xfff0000100200e00). Each DRAM CB costs one 768 MiB
//                        page (M3), so keep the stream count small.
//   GAUDI_PDMA_ENGINE    pdma (default) | edma
//                        WARNING: edma FAULTS THE DEVICE on this card. The
//                        submission is accepted (seq != 0) but the engine never
//                        retires: dmesg shows `EDMA0_QM: err cause: CQ AXI HBW
//                        error, qid = 8` + `EDMA_0-RAZWI SHARED RR HBW RD
//                        error, address 0xfff0000100200e00` + `Going to reset
//                        device`. The EDMA QMAN has no completion queue
//                        configured -- that is the scal/FW configureCQs work
//                        (h3-notes §18), not a DMA detail. Recovery: ~60 s for
//                        the FW reload. h4-oracle-notes §10.
//   GAUDI_PDMA_RUNS      timed repeats (default 10)
int rung_pdma_bw() {
    const uint32_t mb      = gemv_env_u32("GAUDI_PDMA_MB", 235);
    const uint32_t chunk_kb = gemv_env_u32("GAUDI_PDMA_CHUNK_KB", 64);
    const uint32_t runs    = gemv_env_u32("GAUDI_PDMA_RUNS", 10);
    if (mb == 0 || chunk_kb == 0 || runs == 0) {
        printf("[PDMA FAIL] bad knobs (MB %u, chunk %u KiB, runs %u)\n", mb, chunk_kb, runs);
        return 1;
    }
    const uint64_t bytes = (uint64_t) mb * 1024 * 1024;
    const uint32_t chunk = chunk_kb * 1024;

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[PDMA FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[PDMA FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    // destination: a second DRAM buffer (the historical D2D number) or the
    // SRAM window (the M2 transport number). SRAM is a flat device address,
    // so the same LIN_DMA packets work; the rung is standalone, so nothing
    // else owns it during this process.
    const bool sram_dst = [] {
        const char * v = getenv("GAUDI_PDMA_DST");
        return v != nullptr && strcmp(v, "sram") == 0;
    }();

    uint64_t src_va = 0, dst_va = 0;
    {
        const uint64_t sh = hlthunk_device_memory_alloc(fd, bytes, 0, true, false);
        src_va = sh != 0 ? hlthunk_device_memory_map(fd, sh, 0) : 0;
        if (sram_dst) {
            const uint64_t off = 0x1000;  // launcher CB ring lives at +0x1000; rung is standalone
            const uint64_t base = s.hw_ip().sram_base_address;
            const uint64_t size = s.hw_ip().sram_size;
            if (base == 0 || size <= off || bytes > size - off) {
                printf("[PDMA FAIL] SRAM dst: %u MiB does not fit (sram_size 0x%llx @ 0x%llx); "
                       "set GAUDI_PDMA_MB <= %llu\n", mb,
                       (unsigned long long) size, (unsigned long long) base,
                       base == 0 || size <= off ? 0ull : (unsigned long long) ((size - off) >> 20));
                hlthunk_close(fd);
                return 1;
            }
            dst_va = base + off;
        } else {
            const uint64_t dh = hlthunk_device_memory_alloc(fd, bytes, 0, true, false);
            dst_va = dh != 0 ? hlthunk_device_memory_map(fd, dh, 0) : 0;
        }
        if (src_va == 0 || dst_va == 0) {  // handles leak with the process (rung)
            printf("[PDMA FAIL] %s alloc (%u MiB)\n", sram_dst ? "SRAM dst / DRAM src"
                                                               : "DRAM x2", mb);
            hlthunk_close(fd);
            return 1;
        }
    }

    // qids: one DMA stream per chunk of ONE CS, so the measured number is the
    // aggregate a tiling design could actually reach. On Gaudi2 the PDMA block
    // is two QMANs x four streams (see the header); qid 0-3 share QMAN ARC0
    // and one DMA core, qid 4-7 share ARC1 and the second core. Explicit qids
    // are the escape hatch because pdma_user_owned_ch_mask (a G3-only field)
    // is 0 on this part and would clamp every selection to one stream.
    const bool edma = [] {
        const char * v = getenv("GAUDI_PDMA_ENGINE");
        return v != nullptr && strcmp(v, "edma") == 0;
    }();
    std::vector<uint32_t> qids;
    if (edma) {
        // the vendor's 8 EDMA channels (gaudi2_get_ddma_qid): two instances
        // per dcore, four streams each. Instance 1 starts 4 qids after
        // instance 0 in every dcore block.
        const uint32_t all[8] = {
            GAUDI2_QID_DCORE0_EDMA_0_0, GAUDI2_QID_DCORE0_EDMA_0_0 + 4,
            GAUDI2_QID_DCORE1_EDMA_0_0, GAUDI2_QID_DCORE1_EDMA_0_0 + 4,
            GAUDI2_QID_DCORE2_EDMA_0_0, GAUDI2_QID_DCORE2_EDMA_0_0 + 4,
            GAUDI2_QID_DCORE3_EDMA_0_0, GAUDI2_QID_DCORE3_EDMA_0_0 + 4,
        };
        if (const char * qid_env = getenv("GAUDI_PDMA_QIDS"); qid_env != nullptr && qid_env[0] != '\0') {
            // explicit EDMA qids (diagnostic: one dcore at a time)
            for (const std::string & tok : s11_split(qid_env, ',')) {
                const unsigned long q = strtoul(tok.c_str(), nullptr, 0);
                bool ok = false;
                for (uint32_t c = 0; c < 8; c++) {
                    ok = ok || (all[c] == q);
                }
                if (!ok) {
                    printf("[PDMA FAIL] qid %lu is not one of the 8 EDMA channels "
                           "(8/12/48/52/84/88/120/124)\n", q);
                    hlthunk_close(fd);
                    return 1;
                }
                qids.push_back((uint32_t) q);
            }
            if (qids.empty()) {
                printf("[PDMA FAIL] GAUDI_PDMA_QIDS is empty\n");
                hlthunk_close(fd);
                return 1;
            }
        } else {
            const uint32_t chans = gemv_env_u32("GAUDI_PDMA_CHANNELS", 1);
            for (uint32_t i = 0; i < 8 && qids.size() < chans; i++) {
                qids.push_back(all[i]);
            }
            if (qids.empty()) {
                qids.push_back(all[0]);
            }
        }
    } else if (const char * qid_env = getenv("GAUDI_PDMA_QIDS"); qid_env != nullptr && qid_env[0] != '\0') {
        // NB: the compose stack forwards an unset knob as an EMPTY string, so
        // getenv() alone is not "set" (an empty list would otherwise select
        // nothing and fail every arm).
        for (const std::string & tok : s11_split(qid_env, ',')) {
            const unsigned long q = strtoul(tok.c_str(), nullptr, 0);
            if (q >= GAUDI2_QID_DCORE0_EDMA_0_0) {
                // 8.. are EDMA/MME/TPC blocks: a PDMA CB there faults the device
                // (h4: `EDMA0_QM: CQ AXI HBW error` + RAZWI + reset). Refuse.
                printf("[PDMA FAIL] qid %lu is not a PDMA stream (PDMA qids are 0-7; "
                       "8+ are the EDMA block -- use GAUDI_PDMA_ENGINE=edma for that "
                       "probe, on purpose)\n", q);
                hlthunk_close(fd);
                return 1;
            }
            qids.push_back((uint32_t) q);
        }
        if (qids.empty()) {
            printf("[PDMA FAIL] GAUDI_PDMA_QIDS is empty\n");
            hlthunk_close(fd);
            return 1;
        }
    } else if (uint32_t engines = gemv_env_u32("GAUDI_PDMA_ENGINES", 0)) {
        // one stream per QMAN: the only axis on which the hardware can scale
        for (uint32_t e = 0; e < engines && e < 2; e++) {
            qids.push_back(gaudi2_pdma_qid(e));
        }
    } else {
        // streams inside one QMAN (0..N-1). N=1 is the historical single-stream
        // arm and the default, so the default CB layout is unchanged.
        uint32_t chans = gemv_env_u32("GAUDI_PDMA_STREAMS",
                                      gemv_env_u32("GAUDI_PDMA_CHANNELS", 1));
        if (chans > GAUDI2_PQ_PER_QMAN * 2) {
            chans = GAUDI2_PQ_PER_QMAN * 2;  // 8 streams = both QMANs
        }
        for (uint32_t ch = 0; ch < chans; ch++) {
            qids.push_back(gaudi2_pdma_qid(ch / GAUDI2_PQ_PER_QMAN, ch % GAUDI2_PQ_PER_QMAN));
        }
    }
    const uint32_t chans = (uint32_t) qids.size();
    const uint64_t slice = ((bytes / chans) / chunk) * chunk;  // whole packets per engine

    // CB residency. `alloc_cb` maps host memory into the device MMU, which the
    // PDMA engine (host-facing) fetches fine — but that is the leading
    // explanation for h4's EDMA RAZWI at 0xfff0000100200e00, the host-map
    // window: a device-side engine cannot fetch a host CB. GAUDI_PDMA_CB=dram
    // stages every CB into device DRAM with the PDMA host->device copy first,
    // which is the vendor's own step (dma_perf.c, indirect_perf_test).
    const bool cb_in_dram = [] {
        const char * v = getenv("GAUDI_PDMA_CB");
        return v != nullptr && strcmp(v, "dram") == 0;
    }();

    std::vector<hlthunk_session::cb_buffer> cbs(chans);
    std::vector<hlthunk_session::cb_at>     chunks;
    chunks.reserve(chans);
    for (uint32_t i = 0; i < chans; i++) {
        const uint64_t lo = (uint64_t) i * slice;
        const uint64_t hi = i + 1 == chans ? bytes : lo + slice;  // last takes the remainder
        cb::builder    b;
        for (uint64_t off = lo; off < hi; off += chunk) {
            const uint32_t n = (uint32_t) std::min<uint64_t>(chunk, hi - off);
            b.lin_dma(src_va + off, dst_va + off, n, cb::barrier::none);
        }
        b.align_to(64);
        const uint32_t cb_bytes = (uint32_t) b.bytes().size();
        uint64_t       chunk_va = 0;
        if (cb_in_dram) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, cb_bytes, 0, true, false);
            chunk_va = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (chunk_va == 0 || !s.copy_h2d(chunk_va, b.bytes().data(), cb_bytes)) {
                printf("[PDMA FAIL] DRAM CB staging (stream %u, %u bytes)\n", i, cb_bytes);
                hlthunk_close(fd);
                return 1;
            }
        } else {
            if (!s.alloc_cb(cbs[i], cb_bytes)) {
                printf("[PDMA FAIL] CB alloc (stream %u)\n", i);
                hlthunk_close(fd);
                return 1;
            }
            memcpy(cbs[i].host, b.bytes().data(), cb_bytes);
            chunk_va = cbs[i].device_va;
        }
        chunks.push_back({ chunk_va, cb_bytes, qids[i] });
    }
    printf("[PDMA] %u MiB per copy, %u KiB packets, %u stream(s) (qids", mb, chunk_kb, chans);
    for (uint32_t i = 0; i < chans; i++) {
        printf(" %u", qids[i]);
    }
    printf("), dst=%s, cb=%s, %u runs; user-owned ch mask 0x%llx (G3-only field, informational), "
           "edma mask 0x%x\n", sram_dst ? "sram" : "dram", cb_in_dram ? "dram" : "mapped", runs,
           (unsigned long long) s.hw_ip().pdma_user_owned_ch_mask, s.hw_ip().edma_enabled_mask);

    if (sram_dst) {
        // Sentinel so the post-run readback cannot "match" merely because
        // fresh DRAM and untouched SRAM both read as zero.
        std::vector<uint8_t> pat(4096);
        for (size_t i = 0; i < pat.size(); i++) {
            pat[i] = (uint8_t) (i * 7 + 3);
        }
        if (!s.copy_h2d(src_va, pat.data(), pat.size())) {
            printf("[PDMA] SRAM verify: sentinel upload FAILED (numbers still valid)\n");
        }
    }

    std::vector<double> us;
    us.reserve(runs);
    for (uint32_t i = 0; i <= runs; i++) {  // run 0 = warm (first-touch + TLB)
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t seq = s.submit_at_group(chunks.data(), (uint32_t) chunks.size());
        uint32_t       st  = 0;
        const bool     ok  = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
        const auto     t1  = std::chrono::steady_clock::now();
        const double   t   = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (!ok) {
            printf("[PDMA FAIL] copy %u (seq %llu, status %u)\n", i, (unsigned long long) seq, st);
            for (auto & cb : cbs) {
                s.free_cb(cb);
            }
            hlthunk_close(fd);
            return 1;
        }
        if (i > 0) {
            us.push_back(t);
        }
        // A copy reads the source and writes the destination: 2x payload of
        // DRAM traffic for DRAM->DRAM, but only 1x for DRAM->SRAM (the SRAM
        // write does not touch HBM).
        const double dram = (sram_dst ? 1.0 : 2.0) * (double) bytes / t / 1e3;
        printf("[PDMA] run %u%s: %.1f us -> %.1f GB/s payload (%.1f GB/s DRAM traffic)\n", i,
               i == 0 ? " (warm)" : "", t, (double) bytes / t / 1e3, dram);
    }
    std::sort(us.begin(), us.end());
    const double med = us[us.size() / 2];
    const double med_dram = (sram_dst ? 1.0 : 2.0) * (double) bytes / med / 1e3;
    printf("[PDMA RESULT] median %.1f us | %.1f GB/s payload | %.1f GB/s DRAM\n", med,
           (double) bytes / med / 1e3, med_dram);

    if (sram_dst) {
        std::vector<uint8_t> a(4096), b(4096);
        const bool ok = s.copy_d2h(a.data(), src_va, a.size()) &&
                        s.copy_d2h(b.data(), dst_va, b.size());
        printf("[PDMA] SRAM write verify: readback %s, first 4 KiB %s\n",
               ok ? "ok" : "FAILED",
               ok ? (memcmp(a.data(), b.data(), a.size()) == 0 ? "match" : "MISMATCH") : "n/a");
    }

    for (auto & cb : cbs) {
        s.free_cb(cb);
    }
    hlthunk_close(fd);
    return 0;
}

// ⓜ imac_probe — v_i8_mac_x2_acc16_b semantics (Q8_0 groundwork, K8a).
//
// Runs ONE integer MAC and reads the int16 accumulators back, so the operand ->
// lane mapping, the products-per-lane count and the overflow behaviour come
// from silicon rather than from guesswork. Pattern: a[i] = i & 0x7f, b = 1.
// With b == 1 every accumulator lane holds the sum of the a-elements that feed
// it, so the readback names those indices directly.
int rung_imac_probe() {
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[IMAC FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[IMAC FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint64_t a_bytes = 512, b_bytes = 512, o_bytes = 512;  // o = 256 int16
    uint64_t       a_va = 0, b_va = 0, o_va = 0;
    {
        const uint64_t sizes[3] = { a_bytes, b_bytes, o_bytes };
        uint64_t *     vas[3]   = { &a_va, &b_va, &o_va };
        for (int i = 0; i < 3; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[IMAC FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    std::vector<int8_t>  a(a_bytes), b(b_bytes, 1);
    std::vector<int16_t> o(256, -9999);
    if (!s.copy_h2d_direct(b_va, b.data(), b_bytes)) {
        printf("[IMAC FAIL] staging b\n");
        hlthunk_close(fd);
        return 1;
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[IMAC FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }
    gaudi_launch_desc d = {};
    d.kernel_name       = "ggml_imac_probe";
    d.index_space[0]    = 1;
    d.tensors[0]        = { a_va, { 512, 0, 0, 0, 0 }, 1, {} };
    d.tensors[1]        = { b_va, { 512, 0, 0, 0, 0 }, 1, {} };
    d.tensors[2]        = { o_va, { 256, 0, 0, 0, 0 }, 2, {} };
    d.n_inputs          = 2;
    d.n_outputs         = 1;

    // Impulse response: a = 0 except a[p] = 1, b = 1 everywhere. Each output
    // lane reports which operand lanes reach it (and how many times), which is
    // the operand -> lane map the Q8_0 kernel has to be built around.
    printf("[IMAC] impulse response (a[p] = 1, b = 1):\n");
    for (int p = 0; p < 256; p++) {
        if (p != 0 && p != 1 && p != 31 && p != 32 && p != 63 && p != 64 && p != 127 && p != 128 &&
            p != 129 && p != 192 && p != 255) {
            continue;
        }
        std::fill(a.begin(), a.end(), (int8_t) 0);
        a[p] = 1;
        if (!s.copy_h2d_direct(a_va, a.data(), a_bytes)) {
            printf("[IMAC FAIL] staging a (p=%d)\n", p);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        if (l->launch(d) != 0 || !s.copy_d2h_direct(o.data(), o_va, o_bytes)) {
            printf("[IMAC FAIL] p=%d launch/readback\n", p);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        printf("[IMAC]  a[%3d] -> lanes:", p);
        for (int i = 0; i < 256; i++) {
            if (o[i] != 0) {
                printf(" %d=%d", i, o[i]);
            }
        }
        printf("\n");
    }
    delete l;
    hlthunk_close(fd);
    return 0;
}

// pad_probe — K20: what the tensor unit does past dims[0], for reads and for
// writes (see kernels/pad_probe_gaudi2.c). One launch answers both.
int rung_pad_probe() {
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[PADPROBE FAIL] open"); putchar(10);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[PADPROBE FAIL] session attach"); putchar(10);
        hlthunk_close(fd);
        return 1;
    }

    const uint64_t bytes = 256 * 4;
    uint64_t       src_va = 0, rd_va = 0, wr_va = 0;
    {
        uint64_t * vas[3] = { &src_va, &rd_va, &wr_va };
        for (int i = 0; i < 3; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, bytes, 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[PADPROBE FAIL] DRAM alloc %d", i); putchar(10);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    // src 2.0 everywhere (a real read is unmistakable), rd zero (the readback),
    // wr 55.0 canary (a store past the extent shows up as 1.0)
    const uint32_t     pad = 0x7FC00000u;  // quiet NaN: never produced by a copy
    std::vector<float> src(256, 2.0f), rd(256, 0.0f), wr(256, 55.0f);
    if (!s.copy_h2d_direct(src_va, src.data(), bytes) || !s.copy_h2d_direct(rd_va, rd.data(), bytes) ||
        !s.copy_h2d_direct(wr_va, wr.data(), bytes)) {
        printf("[PADPROBE FAIL] staging"); putchar(10);
        hlthunk_close(fd);
        return 1;
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[PADPROBE FAIL] launcher"); putchar(10);
        hlthunk_close(fd);
        return 1;
    }
    gaudi_launch_desc d = {};
    d.kernel_name    = "ggml_pad_probe";
    d.index_space[0] = 1;
    // src declares 8 real lanes + a NaN pad value, so lanes 8.. of the load are past
    d.tensors[0] = {};
    d.tensors[0].device_addr   = src_va;
    d.tensors[0].dims[0]       = 8;
    d.tensors[0].element_size  = 4;
    d.tensors[0].padding_value = pad;
    d.tensors[1] = {};
    d.tensors[1].device_addr  = rd_va;
    d.tensors[1].dims[0]      = 64;
    d.tensors[1].element_size = 4;
    // dst_write declares 8 real lanes, so lanes 8..63 of a full store are past
    d.tensors[2] = {};
    d.tensors[2].device_addr  = wr_va;
    d.tensors[2].dims[0]      = 8;
    d.tensors[2].element_size = 4;
    d.n_inputs  = 1;
    d.n_outputs = 2;

    int rc = 0;
    if (l->launch(d) != 0 || !s.copy_d2h_direct(rd.data(), rd_va, bytes) ||
        !s.copy_d2h_direct(wr.data(), wr_va, bytes)) {
        printf("[PADPROBE FAIL] launch/readback"); putchar(10);
        rc = 1;
    } else {
        int pad_lanes = 0, src_lanes = 0, other = 0;
        for (int i = 0; i < 64; i++) {
            const uint32_t bits = *(const uint32_t *) &rd[i];
            if (bits == pad) {
                pad_lanes++;
            } else if (rd[i] == 2.0f) {
                src_lanes++;
            } else {
                other++;
            }
        }
        printf("[PADPROBE] read past extent (lanes 0..63 of a load at offset 8): pad %d, real %d, other %d",
               pad_lanes, src_lanes, other); putchar(10);
        int wr_past = 0, wr_keep = 0;
        for (int i = 0; i < 64; i++) {
            if (i < 8) {
                if (wr[i] == 1.0f) {
                    wr_keep++;
                }
            } else if (wr[i] == 1.0f) {
                wr_past++;
            }
        }
        printf("[PADPROBE] write past extent: lanes 0..7 written %d/8, lanes 8..63 written %d/56", wr_keep,
               wr_past); putchar(10);
        if (pad_lanes == 56 && src_lanes == 8 && other == 0) {
            printf("[PADPROBE READ PASS] lanes past dims[0] read as the descriptor pad value"); putchar(10);
        } else {
            printf("[PADPROBE READ FAIL] pad %d/56, other %d -- reads do not return the pad value", pad_lanes,
                   other); putchar(10);
        }
        if (wr_past == 0 && wr_keep == 8) {
            printf("[PADPROBE WRITE PASS] stores are clipped to dims[0] (the tail predicates can go)"); putchar(10);
        } else {
            printf("[PADPROBE WRITE FAIL] %d/56 lanes past dims[0] were written (predicates are load-bearing)",
                   wr_past); putchar(10);
        }
    }
    delete l;
    hlthunk_close(fd);
    return rc;
}

// s4_probe — the i8 SHUFFLE's direction encoding on real silicon
// (kernels/s4_probe_gaudi2.c). K28's "64-row work items" shape rests on one
// question: can a byte SHUFFLE move data across the 256-lane register's 64-lane
// groups? The simulator says the gather is group-relative (source =
// 64*(lane>>6) + (dir & 0x7f)), which makes a per-group broadcast of four
// different activation bytes impossible in one instruction. The card is the
// authority, so this rung stages x[i] = i and a handful of direction tables and
// prints, per group, the source offset each lane actually read.
//
//   lane L reads src[?]  with dir = 0x80|i for every lane
//   -> i (absolute)      => a split-item GEMV is buildable as designed
//   -> 64*(L>>6)+i       => group-relative: the shape needs a re-laid-out
//                           activation plane (the K28' form in the handover)
int rung_s4_probe() {
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[S4PROBE FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);  // one launch at a time
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[S4PROBE FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint64_t bytes = 256;
    uint64_t       x_va = 0, dir_va = 0, od_va = 0, ol_va = 0, oa_va = 0;
    {
        uint64_t * vas[5] = { &x_va, &dir_va, &od_va, &ol_va, &oa_va };
        for (int i = 0; i < 5; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, bytes, 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[S4PROBE FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[S4PROBE FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    std::vector<uint8_t> x(bytes), dir(bytes), zero(bytes, 0);
    for (int i = 0; i < 256; i++) {
        x[i] = (uint8_t) i;
    }

    // per_element=false: every lane gets 0x80|dir_index (a constant table).
    // per_element=true : dir[i] = 0x80|(i>>6), the table a split-4 kernel would
    // build from LANE_ID -- this is what the kernel's own build is compared to.
    auto run = [&](bool per_element, uint8_t dir_index, std::vector<uint8_t> & odef,
                   std::vector<uint8_t> & olid, std::vector<uint8_t> & oauto) {
        for (int i = 0; i < 256; i++) {
            dir[i] = (uint8_t) (0x80 | (per_element ? (i >> 6) : dir_index));
        }
        if (!s.copy_h2d_direct(x_va, x.data(), bytes) || !s.copy_h2d_direct(dir_va, dir.data(), bytes) ||
            !s.copy_h2d_direct(od_va, zero.data(), bytes) || !s.copy_h2d_direct(ol_va, zero.data(), bytes) ||
            !s.copy_h2d_direct(oa_va, zero.data(), bytes)) {
            return false;
        }
        gaudi_launch_desc desc = {};
        desc.kernel_name    = "ggml_s4_probe";
        desc.index_space[0] = 1;
        for (int i = 0; i < 2; i++) {
            desc.tensors[i]              = {};
            desc.tensors[i].device_addr  = i == 0 ? x_va : dir_va;
            desc.tensors[i].dims[0]      = 256;
            desc.tensors[i].element_size = 1;
        }
        const uint64_t outs[3] = { od_va, ol_va, oa_va };
        for (int i = 0; i < 3; i++) {
            desc.tensors[2 + i]              = {};
            desc.tensors[2 + i].device_addr  = outs[i];
            desc.tensors[2 + i].dims[0]      = 256;
            desc.tensors[2 + i].element_size = 1;
        }
        desc.n_inputs  = 2;
        desc.n_outputs = 3;
        if (l->launch(desc) != 0 || !s.copy_d2h_direct(odef.data(), od_va, bytes) ||
            !s.copy_d2h_direct(olid.data(), ol_va, bytes) || !s.copy_d2h_direct(oauto.data(), oa_va, bytes)) {
            return false;
        }
        return true;
    };

    std::vector<uint8_t> odef(256), olid(256), oauto(256);
    int                  rc = 0;

    if (!run(false, 0, odef, olid, oauto)) {
        printf("[S4PROBE FAIL] launch dir=0\n");
        rc = 1;
    } else {
        printf("[S4PROBE] dir 0x80 (every lane), source offset read per group:");
        const int probe_lanes[] = { 0, 63, 64, 127, 128, 191, 192, 255 };
        for (int lane : probe_lanes) {
            printf(" L%d=%u", lane, (unsigned) odef[lane]);
        }
        putchar(10);
        printf("[S4PROBE] lane id: L0=%u L64=%u L128=%u L255=%u\n", (unsigned) olid[0], (unsigned) olid[64],
               (unsigned) olid[128], (unsigned) olid[255]);
        const bool absolute = odef[64] == 0 && odef[128] == 0;
        const bool relative = odef[64] == 64 && odef[128] == 128;
        if (relative) {
            printf("[S4PROBE] GROUP-RELATIVE gather (source = 64*(lane>>6) + idx): a per-group "
                   "broadcast of 4 different bytes is NOT one instruction\n");
        } else if (absolute) {
            printf("[S4PROBE] ABSOLUTE gather: the split-4 shape is buildable as designed\n");
        } else {
            printf("[S4PROBE] UNEXPECTED map — record the numbers above\n");
        }
    }

    // the direction a kernel builds from LANE_ID must match a host table with
    // the same per-element values (dir[i] = 0x80|(i>>6))
    if (!run(true, 0, odef, olid, oauto)) {
        printf("[S4PROBE FAIL] launch per-element dir\n");
        rc = 1;
    } else {
        printf("[S4PROBE] lane-id-built direction == host-built per-element table: %s\n",
               memcmp(oauto.data(), odef.data(), 256) == 0 ? "yes" : "no");
    }

    delete l;
    hlthunk_close(fd);
    return rc;
}

// x2_zp_probe — which operand does `v_i8_mac_x2_zp_b`'s zero point subtract
// from, and is the x2 lane map unchanged? (kernels/x2_zp_probe_gaudi2.c)
//
// The Q4_0 zero-point diet is only correct if zp applies to the weight operand.
// One instruction, patterns that separate the three possibilities, then a
// one-hot sweep for the lane map. Print-only: the printed numbers are the spec
// the kernel is written against.
int rung_x2_zp_probe() {
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[ZPPROBE FAIL] open"); putchar(10);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);  // one launch at a time: the readback must see it
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[ZPPROBE FAIL] session attach"); putchar(10);
        hlthunk_close(fd);
        return 1;
    }

    const uint64_t in_bytes  = 256;
    const uint64_t out_bytes = 256 * 4;   // 256 int32 (mode 0); 256 int16 = 512 B (mode 1)
    uint64_t       va[4] = { 0, 0, 0, 0 };
    uint64_t       out_va = 0, mode_va = 0, zp_va = 0;
    for (int i = 0; i < 4; i++) {
        const uint64_t h = hlthunk_device_memory_alloc(fd, in_bytes, 0, true, false);
        va[i] = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
        if (va[i] == 0) {
            printf("[ZPPROBE FAIL] DRAM alloc %d", i); putchar(10);
            hlthunk_close(fd);
            return 1;
        }
    }
    {
        const uint64_t h = hlthunk_device_memory_alloc(fd, out_bytes, 0, true, false);
        out_va = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
        if (out_va == 0) {
            printf("[ZPPROBE FAIL] DRAM alloc out"); putchar(10);
            hlthunk_close(fd);
            return 1;
        }
    }
    // h226: the runtime arm selector (i32) — 0 = int32-zp arm, 1 = acc16-zp arm.
    {
        const uint64_t h = hlthunk_device_memory_alloc(fd, 4, 0, true, false);
        mode_va = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
        if (mode_va == 0) {
            printf("[ZPPROBE FAIL] DRAM alloc mode"); putchar(10);
            hlthunk_close(fd);
            return 1;
        }
    }
    // h226: the ONE runtime zero point both MACs read (stage 8 for int32, -8 for
    // acc16). A runtime value is what lets the two literal-zp MACs share one
    // function (see the kernel header): one live %ZP_REG instead of two.
    {
        const uint64_t h = hlthunk_device_memory_alloc(fd, 4, 0, true, false);
        zp_va = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
        if (zp_va == 0) {
            printf("[ZPPROBE FAIL] DRAM alloc zp"); putchar(10);
            hlthunk_close(fd);
            return 1;
        }
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[ZPPROBE FAIL] launcher"); putchar(10);
        hlthunk_close(fd);
        return 1;
    }

    // One launch of the staged device buffers. mode selects the arm inside the
    // body; the out tensor's element width follows the stored type so each
    // arm's 256 lanes read back contiguously (int32 x4 quarters, or int16 x2
    // halves).
    auto launch = [&](int mode) {
        gaudi_launch_desc desc = {};
        desc.kernel_name    = "ggml_x2_zp_probe";
        desc.index_space[0] = 1;
        for (int i = 0; i < 4; i++) {
            desc.tensors[i] = {};
            desc.tensors[i].device_addr  = va[i];
            desc.tensors[i].dims[0]      = 256;
            desc.tensors[i].element_size = 1;
        }
        desc.tensors[4] = {};
        desc.tensors[4].device_addr  = mode_va;
        desc.tensors[4].dims[0]      = 1;
        desc.tensors[4].element_size = 4;
        desc.tensors[5] = {};
        desc.tensors[5].device_addr  = zp_va;
        desc.tensors[5].dims[0]      = 1;
        desc.tensors[5].element_size = 4;
        desc.tensors[6] = {};
        desc.tensors[6].device_addr  = out_va;
        desc.tensors[6].dims[0]      = 256;
        desc.tensors[6].element_size = (mode & 1) ? 2 : 4;
        desc.n_inputs  = 6;
        desc.n_outputs = 1;
        return l->launch(desc) == 0;
    };

    std::vector<uint8_t> raw(out_bytes);
    std::vector<int64_t> o(256, 0);

    auto decode = [&](int mode) {
        o.assign(256, 0);
        if (mode & 1) {
            const int16_t * p = reinterpret_cast<const int16_t *>(raw.data());
            for (int i = 0; i < 256; i++) o[i] = p[i];
        } else {
            const int32_t * p = reinterpret_cast<const int32_t *>(raw.data());
            for (int i = 0; i < 256; i++) o[i] = p[i];
        }
    };

    // Stage the four operands + mode + zp, launch, read back, decode into `o`.
    // zp is 8 for the int32 arm and -8 for the acc16 arm (each arm's own value).
    // h232: zp_override lets a caller stage an explicit zero point. The acc16
    // B/D sweeps use zp = 0 so a one-hot weight position reads exactly 1 in the
    // lane(s) that consume it (with the shipped -8 every lane reads -8 and the
    // position lane reads -7, which hides the map). INT32_MIN = "use the arm's
    // own value", so every pre-h232 call is byte-identical.
    auto stage_and_run = [&](int mode, const std::vector<int8_t> in[4], int32_t zp_override = INT32_MIN) {
        const int32_t mv = mode;
        const int32_t zv = (zp_override != INT32_MIN) ? zp_override : ((mode & 1) ? -8 : 8);
        std::vector<uint8_t> zero(out_bytes, 0);
        if (!s.copy_h2d_direct(va[0], in[0].data(), in_bytes) || !s.copy_h2d_direct(va[1], in[1].data(), in_bytes) ||
            !s.copy_h2d_direct(va[2], in[2].data(), in_bytes) || !s.copy_h2d_direct(va[3], in[3].data(), in_bytes) ||
            !s.copy_h2d_direct(mode_va, &mv, sizeof(mv)) || !s.copy_h2d_direct(zp_va, &zv, sizeof(zv)) ||
            !s.copy_h2d_direct(out_va, zero.data(), out_bytes)) {
            return false;
        }
        if (!launch(mode)) return false;
        if (!s.copy_d2h_direct(raw.data(), out_va, out_bytes)) return false;
        decode(mode);
        return true;
    };

    // Four uniform 256-byte operands.
    auto run = [&](int mode, int a_val, int b_val, int c_val, int d_val) {
        const std::vector<int8_t> in[4] = { std::vector<int8_t>(256, (int8_t) a_val),
                                            std::vector<int8_t>(256, (int8_t) b_val),
                                            std::vector<int8_t>(256, (int8_t) c_val),
                                            std::vector<int8_t>(256, (int8_t) d_val) };
        return stage_and_run(mode, in);
    };

    // One-hot in operand `which` (0 = a, 1 = b, 2 = c, 3 = d) with its pair
    // partner (b / d) all ones, so only the accumulator lane(s) that read
    // position p light. h232: zp_override is forwarded to stage_and_run so the
    // B/D sweeps can use zp = 0; the existing calls keep the arm default.
    auto run_onehot = [&](int mode, int which, int p, int32_t zp_override = INT32_MIN) {
        std::vector<int8_t> in[4] = { std::vector<int8_t>(256, 0), std::vector<int8_t>(256, 0),
                                      std::vector<int8_t>(256, 0), std::vector<int8_t>(256, 0) };
        in[which][p]  = 1;
        in[which ^ 1] = std::vector<int8_t>(256, 1);  // partner: b (0^1) or d (2^1)
        return stage_and_run(mode, in, zp_override);
    };

    auto nonzero = [&]() { int n = 0; for (int64_t v : o) n += v != 0; return n; };
    auto lit_lanes = [&]() { std::vector<int> ls; for (int i = 0; i < 256; i++) if (o[i] != 0) ls.push_back(i); return ls; };

    int rc = 0;

    // ===== mode 0: the ORIGINAL int32-zp arm — must reproduce 2026-10-30 =====
    // zp staged 8, so the zero point is an ADD on the weight operand: a*(b+8).
    if (!run(0, 1, 9, 0, 0)) {
        printf("[ZPPROBE FAIL] i32 launch 1"); putchar(10);
        rc = 1;
    } else {
        printf("[ZPPROBE i32] a=1 b=9 c=0 d=0 -> lane0 %lld, nonzero %d/256 (expect 17)\n",
               (long long) o[0], nonzero());
        if (o[0] == 17) {
            printf("[ZPPROBE i32] zp applies to the SECOND operand of each pair (b/d = weights) as an ADD: reproduces 2026-10-30\n");
        } else if (o[0] == 1) {
            printf("[ZPPROBE i32] zp applied as a SUBTRACT on b -- the int32 arm shifted; check the staged zp\n");
        } else {
            printf("[ZPPROBE i32] UNEXPECTED -- the int32 arm does not reproduce 2026-10-30\n");
        }
    }
    if (!run(0, 9, 1, 0, 0)) {
        printf("[ZPPROBE FAIL] i32 launch 2"); putchar(10);
        rc = 1;
    } else {
        printf("[ZPPROBE i32] a=9 b=1 c=0 d=0 -> lane0 %lld (expect 81)\n", (long long) o[0]);
    }
    if (!run(0, 1, 9, 1, 9)) {
        printf("[ZPPROBE FAIL] i32 launch 3"); putchar(10);
        rc = 1;
    } else {
        printf("[ZPPROBE i32] a=1 b=9 c=1 d=9 -> lane0 %lld (expect 34, two pairs)\n", (long long) o[0]);
    }
    // int32 lane-map cross-check (known: one-hot a[0..3] -> lanes 0/64/128/192)
    for (int p = 0; p < 4; p++) {
        if (!run_onehot(0, 0, p)) { printf("[ZPPROBE FAIL] i32 one-hot %d\n", p); rc = 1; break; }
        printf("[ZPPROBE i32] one-hot a[%d] -> lanes:", p);
        for (int i : lit_lanes()) printf(" %d:%lld", i, (long long) o[i]);
        putchar(10);
    }

    // ===== mode 1: the h226 acc16-zp arm (zp staged -8) ======================
    // control — a all-zero, b=1: no operand lights (zp is on b as measured for
    // int32, so an all-zero activation keeps every lane zero).
    if (!run(1, 0, 1, 0, 0)) {
        printf("[ZPPROBE FAIL] a16 control"); putchar(10); rc = 1;
    } else {
        printf("[ZPPROBE a16] control a=0 b=1 -> nonzero %d/256, lane0 %lld\n", nonzero(), (long long) o[0]);
    }
    // one position product
    if (!run(1, 1, 1, 0, 0)) {
        printf("[ZPPROBE FAIL] a16 p0"); putchar(10); rc = 1;
    } else {
        printf("[ZPPROBE a16] a=1 b=1 c=0 d=0 -> lanes:");
        for (int i : lit_lanes()) printf(" %d:%lld", i, (long long) o[i]);
        putchar(10);
    }
    // both pairs, all ones: products per lane
    if (!run(1, 1, 1, 1, 1)) {
        printf("[ZPPROBE FAIL] a16 all-ones"); putchar(10); rc = 1;
    } else {
        printf("[ZPPROBE a16] all ones -> lane0 %lld (two products if the pairs add into one lane)\n", (long long) o[0]);
    }

    // h232 pre-registered predictions for the acc16 x2 B/D port maps, p = 0..7.
    //   P2 = the h226 A map, L2(p) = (p>>1) + 128*(p&1)                 (2-way)
    //   P4 = the h229 weight-port map, L4(p) = (p>>2) + 64*((p>>1)&1) + 128*(p&1) (4-way)
    // The two agree only at p = 0, 1, 254, 255 and first differ at p = 2.
    // Printed into the card log so the run carries its own falsification bar.
    printf("[ZPPROBE a16] prediction p=0..7: P2 0,128,1,129,2,130,3,131 | "
           "P4 0,128,64,192,1,129,65,193\n");

    // full one-hot sweep: operand a (b=1), then operand c (d=1)
    int lane_of_a[256], lane_of_c[256];
    for (int p = 0; p < 256; p++) lane_of_a[p] = lane_of_c[p] = -1;
    printf("[ZPPROBE a16] one-hot sweep  p -> acc lane(s) "
           "(int16: 0..127 = v1 low half, 128..255 = v2 high half)\n");
    for (int p = 0; p < 256 && rc == 0; p++) {
        if (!run_onehot(1, 0, p)) { printf("[ZPPROBE FAIL] a16 a-onehot %d\n", p); rc = 1; break; }
        const std::vector<int> ls = lit_lanes();
        if (ls.size() == 1) lane_of_a[p] = ls[0];
        printf("[ZPPROBE a16 A] p=%3d ->", p);
        if (ls.empty()) printf(" (none)");
        for (int i : ls) printf(" %d:%lld", i, (long long) o[i]);
        putchar(10);
    }
    for (int p = 0; p < 256 && rc == 0; p++) {
        if (!run_onehot(1, 2, p)) { printf("[ZPPROBE FAIL] a16 c-onehot %d\n", p); rc = 1; break; }
        const std::vector<int> ls = lit_lanes();
        if (ls.size() == 1) lane_of_c[p] = ls[0];
        printf("[ZPPROBE a16 C] p=%3d ->", p);
        if (ls.empty()) printf(" (none)");
        for (int i : ls) printf(" %d:%lld", i, (long long) o[i]);
        putchar(10);
    }

    // derived-map check: which candidate formula reproduces the measured map?
    if (rc == 0) {
        int m2 = 0, m4 = 0;
        for (int p = 0; p < 256; p++) {
            const int two  = 128 * (p & 1) + (p >> 1);                            // h208 2-way
            const int four = 4 * (p & 63) + 2 * ((p >> 7) & 1) + ((p >> 6) & 1);  // int32 x2 4-way
            if (lane_of_a[p] == two)  m2++;
            if (lane_of_a[p] == four) m4++;
        }
        printf("[ZPPROBE a16] A-onehot matches: h208-2way %d/256 ; int32-4way %d/256\n", m2, m4);
        int same = 0;
        for (int p = 0; p < 256; p++) if (lane_of_c[p] == lane_of_a[p]) same++;
        printf("[ZPPROBE a16] C-onehot lane == A-onehot lane on %d/256 positions "
               "(2x: C/D adds into the same lane)\n", same);
        // compact A map for the record, 8 entries per line
        for (int p = 0; p < 256; p++) {
            printf("%s%3d:%4d", (p % 8 == 0) ? "  mapA " : "", p, lane_of_a[p]);
            if (p % 8 == 7) putchar(10);
        }
    }

    // ===== h232: the acc16 x2 B (weight) and D port maps, one-hot, zp = 0 =====
    // The A/C sweeps above stay the controls. A B one-hot at p with A all ones
    // reads a*(b+0) = 1 in exactly the lane(s) that consume weight position p,
    // so the map is the lit lane. D is the second pair, with C as its partner.
    int lane_of_b[256], lane_of_d[256];
    for (int p = 0; p < 256; p++) lane_of_b[p] = lane_of_d[p] = -1;
    printf("[ZPPROBE a16] B/D one-hot sweep: zp=0, weight position p -> acc lane(s) "
           "(int16: 0..127 = v1 low half, 128..255 = v2 high half)\n");
    for (int p = 0; p < 256 && rc == 0; p++) {
        if (!run_onehot(1, 1, p, 0)) { printf("[ZPPROBE FAIL] a16 b-onehot %d\n", p); rc = 1; break; }
        const std::vector<int> ls = lit_lanes();
        if (ls.size() == 1) lane_of_b[p] = ls[0];
        printf("[ZPPROBE a16 B] p=%3d ->", p);
        if (ls.empty()) printf(" (none)");
        for (int i : ls) printf(" %d:%lld", i, (long long) o[i]);
        putchar(10);
    }
    for (int p = 0; p < 256 && rc == 0; p++) {
        if (!run_onehot(1, 3, p, 0)) { printf("[ZPPROBE FAIL] a16 d-onehot %d\n", p); rc = 1; break; }
        const std::vector<int> ls = lit_lanes();
        if (ls.size() == 1) lane_of_d[p] = ls[0];
        printf("[ZPPROBE a16 D] p=%3d ->", p);
        if (ls.empty()) printf(" (none)");
        for (int i : ls) printf(" %d:%lld", i, (long long) o[i]);
        putchar(10);
    }

    // pairing arm: A[p] = 1, B[q] = 1, C = D = 0, zp = 0. A lane lights only if
    // ONE lane reads both A position p and B position q, so this separates
    // "different port maps" (diagonal only) from "a fixed index offset" (a
    // shifted diagonal) and from "shared positions" (a whole row/column).
    {
        const int pairs[][2] = { { 0, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 }, { 1, 0 }, { 1, 1 }, { 1, 2 }, { 1, 3 },
                                 { 2, 0 }, { 2, 1 }, { 2, 2 }, { 2, 3 }, { 3, 0 }, { 3, 1 }, { 3, 2 }, { 3, 3 },
                                 { 1, 7 }, { 7, 1 } };
        printf("[ZPPROBE a16] pairing arm: a[p]=1 b[q]=1 c=d=0 zp=0\n");
        for (const auto & pr : pairs) {
            if (rc != 0) break;
            std::vector<int8_t> in[4] = { std::vector<int8_t>(256, 0), std::vector<int8_t>(256, 0),
                                          std::vector<int8_t>(256, 0), std::vector<int8_t>(256, 0) };
            in[0][pr[0]] = 1;
            in[1][pr[1]] = 1;
            if (!stage_and_run(1, in, 0)) { printf("[ZPPROBE FAIL] a16 pair %d,%d\n", pr[0], pr[1]); rc = 1; break; }
            const std::vector<int> ls = lit_lanes();
            printf("[ZPPROBE a16 PAIR] a[%d] b[%d] ->", pr[0], pr[1]);
            if (ls.empty()) printf(" (none)");
            for (int i : ls) printf(" %d:%lld", i, (long long) o[i]);
            putchar(10);
        }
    }

    // match the measured B and D maps against the two pre-registered candidates
    if (rc == 0) {
        auto L2 = [](int p) { return (p >> 1) + 128 * (p & 1); };
        auto L4 = [](int p) { return (p >> 2) + 64 * ((p >> 1) & 1) + 128 * (p & 1); };
        int b2 = 0, b4 = 0, d2 = 0, d4 = 0;
        int b_first2 = -1, b_first4 = -1, d_first2 = -1, d_first4 = -1;
        for (int p = 0; p < 256; p++) {
            const int mb = lane_of_b[p], md = lane_of_d[p];
            if (mb == L2(p)) b2++;
            if (mb == L4(p)) b4++;
            if (md == L2(p)) d2++;
            if (md == L4(p)) d4++;
            if (b_first2 < 0 && mb != L2(p)) b_first2 = p;
            if (b_first4 < 0 && mb != L4(p)) b_first4 = p;
            if (d_first2 < 0 && md != L2(p)) d_first2 = p;
            if (d_first4 < 0 && md != L4(p)) d_first4 = p;
        }
        printf("[ZPPROBE a16 B] 2-way %d/256 4-way %d/256 (first diff p=%d vs P2, p=%d vs P4)\n",
               b2, b4, b_first2, b_first4);
        printf("[ZPPROBE a16 D] 2-way %d/256 4-way %d/256 (first diff p=%d vs P2, p=%d vs P4)\n",
               d2, d4, d_first2, d_first4);
    }

    delete l;
    hlthunk_close(fd);
    return rc;
}

// h236 positive control for rung_m6_dccm: prove that the same gaudi_cfg_read
// path the DCCM scan uses observes a cfg dword that is known to move. Launch
// the existing signal_gaudi2 kernel once exactly as rung_so_signal does — the
// engine adds 1 to its descriptor sync object on retirement (desc.so.message =
// 0x80000001, desc.so.addr = gaudi_so_addr(dcore, 0)) — and read that SOB
// before and after. With the default qid (gaudi2_tpc_qid(18) = dcore3/tpc0) the
// SO is dcore3 slot0: LAUNCH_SO_BASE | 0xFC7006D8 = 0x1000007FFC7006D8, the
// address the so_signal card logs read 0x0 -> 0x1. Returns true only when the
// reset read 0x0 and the post-launch read 0x1.
static bool m6_positive_control(int fd) {
    char def_path[512];
    snprintf(def_path, sizeof(def_path), "%s/signal_gaudi2.o", GAUDI_KERNEL_ELF_DIR);
    const char * path = getenv("GAUDI_SIGNAL_TEXT");
    if (path == nullptr || path[0] == '\0') {
        path = access(def_path, R_OK) == 0 ? def_path : "kernels/signal_gaudi2.o";
    }
    FILE * f = path != nullptr ? fopen(path, "rb") : nullptr;
    if (f == nullptr) {
        printf("[M6DCCM POS] FAIL: cannot open %s\n", path != nullptr ? path : "(null)");
        return false;
    }
    std::vector<uint8_t> elf;
    {
        uint8_t chunk[4096];
        size_t  n;
        while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
            elf.insert(elf.end(), chunk, chunk + n);
        }
        fclose(f);
    }
    tpc_elf     tpc;
    std::string err;
    if (!load_tpc_elf(elf.data(), elf.size(), tpc, err)) {
        printf("[M6DCCM POS] FAIL: %s: %s\n", path, err.c_str());
        return false;
    }

    const uint32_t qid   = g_qid_override ? g_qid_override : gaudi2_tpc_qid(18);  // dcore3/tpc0
    const uint32_t dcore = gaudi2_qid_dcore(qid);
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[M6DCCM POS] FAIL: session attach\n");
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // the so_signal launch path
    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[M6DCCM POS] FAIL: hw_ip\n");
        return false;
    }

    constexpr uint64_t LAUNCH_SO_BASE = 0x1000007F00000000ull;
    const uint32_t     so_off = gaudi_so_addr(dcore, 0);  // slot 0
    const uint64_t     so_abs = LAUNCH_SO_BASE | (uint64_t) so_off;
    constexpr uint32_t VALUE  = 0x600D600Du;

    const uint64_t        sram = hw.sram_base_address;
    const uint64_t        k_va = sram + 0x00000;
    const uint64_t        v_va = sram + 0x10000;
    const uint64_t        c_va = sram + 0x20000;
    std::vector<uint32_t> val(1, VALUE), ctl(1, 0);
    if (!sram_write(fd, s, k_va, tpc.tpc_binary, tpc.tpc_binary_size, "kernel") ||
        !sram_write(fd, s, v_va, val.data(), sizeof(uint32_t), "value") ||
        !sram_write(fd, s, c_va, ctl.data(), sizeof(uint32_t), "control")) {
        printf("[M6DCCM POS] FAIL: SRAM staging\n");
        return false;
    }

    const auto submit_cb = [&](const cb::builder & b, const char * tag) -> bool {
        hlthunk_session::cb_buffer cbs{};
        uint32_t                   pay = (uint32_t) b.bytes().size();
        if (!s.alloc_cb(cbs, pay)) {
            printf("[M6DCCM POS] FAIL: %s: CB alloc\n", tag);
            return false;
        }
        memcpy(cbs.host, b.bytes().data(), pay);
        const uint64_t seq = s.submit_group(&cbs, &pay, 1, qid);
        uint32_t       st  = 0xFFFF;
        const bool     ok  = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
        s.free_cb(cbs);
        printf("[M6DCCM POS] %s (seq %llu status %u)\n", tag, (unsigned long long) seq, st);
        return ok;
    };

    // the so_signal two-word reset, so "before" is a real 0
    cb::builder reset;
    reset.msg_long(so_abs, sm_objs::SOB_LONG_RESET, cb::barrier::none);
    reset.msg_long(so_abs, 0, cb::barrier::none);
    reset.nop();
    if (!submit_cb(reset, "SO reset chunk")) {
        return false;
    }

    uint32_t   before = 0xFFFFFFFFu, after = 0xFFFFFFFFu;
    const bool rb0 = gaudi_cfg_read(fd, so_abs, &before);
    printf("[M6DCCM POS] before launch: SO 0x%llx = 0x%08x%s\n", (unsigned long long) so_abs,
           rb0 ? before : 0, rb0 ? "" : " [read failed]");

    // one launch: the engine adds 1 to its descriptor sync object on retirement
    tpc::desc d        = {};
    d.tensors[0]       = tpc::make_tensor_1d(c_va, 1, 4);
    d.tensors[1]       = tpc::make_tensor_1d(v_va, 1, 4);
    d.so.message       = 0x80000001u;
    d.so.addr          = so_off;
    d.k.kernel_base_lo = (uint32_t) (k_va & 0xFFFFFFFFu);
    d.k.kernel_base_hi = (uint32_t) (k_va >> 32);
    d.k.tid[0][1]      = 1;
    d.k.kernel_config  = tpc::default_kernel_config(0);
    cb::builder b;
    tpc::build_program(b, d, k_va, nullptr, /*pulses*/ 0, /*exec_eng_barrier*/ true);
    const bool launched = submit_cb(b, "signal_gaudi2 launch (SO +1)");

    const bool rb1 = gaudi_cfg_read(fd, so_abs, &after);
    printf("[M6DCCM POS] after launch:  SO 0x%llx = 0x%08x%s\n", (unsigned long long) so_abs,
           rb1 ? after : 0, rb1 ? "" : " [read failed]");
    const bool ok = launched && rb0 && rb1 && before == 0 && after == 1;
    printf("[M6DCCM POS] %s: 0x%08x -> 0x%08x (want 0x00000000 -> 0x00000001)\n",
           ok ? "PASS" : "FAIL", rb0 ? before : 0, rb1 ? after : 0);
    return ok;
}

// h239: the `launcher` arm of rung_m6_dccm. The `raw` arm reads the four QMAN
// DCCM blocks through a read-only fd that has never submitted anything; this
// helper puts the SAME fd through the real launch path first, so the two arms
// differ only in whether a launch has initialised the device behind the
// addresses (an uninitialised QMAN is the h236 zero-block hypothesis).
//
// The sequence is the production one every rung_spmu_probe fixture uses:
//   gaudi_session_for_fd(fd)      the per-fd session the backend/launcher share
//   create_hlthunk_launcher(fd)   the real hlthunk launcher over that fd (it
//                                 shares the fd — this driver allows one open)
//   hlthunk_device_memory_alloc/map + session.copy_h2d_direct
//                                 one deterministic operand pair, staged as
//                                 counters_fixture_open stages its plane
//   launcher::launch + synchronize one real TPC launch, waited for
// The kernel is the shipped ggml_stream_load body in the descriptor form
// counters_fixture_open builds (weight {K,rows}, one work item per row, output
// {rows*64}); K=4096/N=8 keeps the staged plane at 128 KB. The launch is pinned
// to dcore0 because dcore0's four TPC QMANs are the blocks the rung reads.
//
// Returns the live launcher — the caller deletes it next to the fd, keeping the
// initialised context up across the reads — or nullptr.
static launcher * m6_launcher_arm_init(int fd) {
    setenv("GAUDI_SUBMIT", "legacy", 1);  // the fixtures' direct-CS path
    setenv("GGML_GAUDI_BATCH", "0", 1);   // one launch per CS
    if (const char * m = getenv("GGML_GAUDI_TPC_DCORE_MASK"); m == nullptr || m[0] == '\0') {
        setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);  // dcore0: the blocks read below
    }

    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[M6DCCM CTX] FAIL: session attach\n");
        return nullptr;
    }
    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[M6DCCM CTX] FAIL: create_hlthunk_launcher\n");
        return nullptr;
    }

    constexpr uint32_t K = 4096, N = 8;  // ggml_stream_load requires K % 64 == 0
    // the two operand handles are leaked with the process, exactly as the
    // spmu fixtures do (a bring-up rung is one launch and one exit)
    const uint64_t     w_bytes = (uint64_t) K * N * 4;
    const uint64_t     o_bytes = (uint64_t) N * 64 * 4;
    const uint64_t     hw      = hlthunk_device_memory_alloc(fd, w_bytes, 0, true, false);
    const uint64_t     ho      = hlthunk_device_memory_alloc(fd, o_bytes, 0, true, false);
    const uint64_t     w_va    = hw != 0 ? hlthunk_device_memory_map(fd, hw, 0) : 0;
    const uint64_t     o_va    = ho != 0 ? hlthunk_device_memory_map(fd, ho, 0) : 0;
    if (w_va == 0 || o_va == 0) {
        printf("[M6DCCM CTX] FAIL: DRAM alloc for the launch operands\n");
        delete l;
        return nullptr;
    }

    std::vector<float> plane((size_t) K * N);
    for (uint32_t row = 0; row < N; row++) {
        for (uint32_t kk = 0; kk < K; kk++) {
            plane[(size_t) row * K + kk] = (float) row + (float) (kk / 64);
        }
    }
    if (!s.copy_h2d_direct(w_va, plane.data(), plane.size() * sizeof(float))) {
        printf("[M6DCCM CTX] FAIL: operand staging\n");
        delete l;
        return nullptr;
    }

    gaudi_launch_desc d = {};
    d.kernel_name    = "ggml_stream_load";
    d.index_space[0] = N;  // one work item per row
    d.tensors[0]     = { w_va, { K, N, 0, 0, 0 }, 4, {} };
    d.tensors[1]     = { o_va, { N * 64, 0, 0, 0, 0 }, 4, {} };
    d.n_inputs       = 1;
    d.n_outputs      = 1;
    if (l->launch(d) != 0) {
        printf("[M6DCCM CTX] FAIL: ggml_stream_load launch\n");
        delete l;
        return nullptr;
    }
    if (l->synchronize() != 0) {
        printf("[M6DCCM CTX] FAIL: launch did not retire\n");
        delete l;
        return nullptr;
    }
    printf("[M6DCCM CTX] launcher: ggml_stream_load %ux%u retired on the rung's own fd "
           "(gaudi_session_for_fd + create_hlthunk_launcher + one launch, dcore mask %s)\n",
           K, N, getenv("GGML_GAUDI_TPC_DCORE_MASK"));
    return l;
}

// ⓜ m6_dccm — h233: dump each dcore0 TPC QMAN's DCCM window through READBLOCK.
//
// The four QMANs 20/24/28/32 are dcore0 TPC0-3. Their DCCM block bases are
// 0x4000000/0x4010000/0x4020000/0x4030000 relative to CFG_BASE
// (0x1000007FF8000000), and the QMAN's DCCM view starts at +0x1490. This reads
// base+0x1480 .. base+0x14c0 (17 dwords, inclusive) per block and aborts on the
// first rc != 0. Print-only: the numbers are the whole result.
//
// NEVER read the alias 0x1000007FFCA01490 — h225 reset the card on that one.
//
// h239 context selector (GAUDI_M6_CONTEXT):
//   raw       (default) the h236 arm, unchanged: a read-only fd, READBLOCK only
//   launcher  the same fd, but first put through the real launch path
//             (session + hlthunk launcher + one waited-for TPC launch), then
//             the same positive control and the same four-block 0x8000 scan
// One fd/context per process by design: the arms are two sequential
// invocations of the container, not two open contexts in one process.
//
// h241 window selector (GAUDI_M6_WINDOW):
//   low   (default) the h239 scan, unchanged: +0x0..+0x7FFC per block
//   qman  +0xA000..+0xFFFC, the QMAN register window (QMAN_DCCM_WINDOW)
//   both  low first, then qman
// The 17-dword +0x1480..+0x14c0 arm is unchanged and runs in every arm.
//
// h244 block selector (GAUDI_M6_BLOCK):
//   tpc  (default) the four dcore0 TPC QMANs, qid 20/24/28/32
//   mme  the dcore0 MME QMAN ARC (cpu 31, qid 16); its window also carries
//        MME_CTRL_LO at +0xB000 (the raw-scal poll's MME_BASE)
int rung_m6_dccm() {
    const char * ctx_env      = getenv("GAUDI_M6_CONTEXT");
    const char * ctx          = ctx_env != nullptr && ctx_env[0] != '\0' ? ctx_env : "raw";
    const bool   ctx_launcher = strcmp(ctx, "launcher") == 0;
    if (!ctx_launcher && strcmp(ctx, "raw") != 0) {
        printf("[M6DCCM FAIL] unknown GAUDI_M6_CONTEXT '%s' (raw | launcher)\n", ctx);
        return 1;
    }
    const char * win_env  = getenv("GAUDI_M6_WINDOW");
    const char * win      = win_env != nullptr && win_env[0] != '\0' ? win_env : "low";
    const bool   win_low  = strcmp(win, "low") == 0;
    const bool   win_qman = strcmp(win, "qman") == 0;
    const bool   win_both = strcmp(win, "both") == 0;
    if (!win_low && !win_qman && !win_both) {
        printf("[M6DCCM FAIL] unknown GAUDI_M6_WINDOW '%s' (low | qman | both)\n", win);
        return 1;
    }
    const char * blk_env = getenv("GAUDI_M6_BLOCK");
    const char * blk     = blk_env != nullptr && blk_env[0] != '\0' ? blk_env : "tpc";
    const bool   blk_mme = strcmp(blk, "mme") == 0;
    if (!blk_mme && strcmp(blk, "tpc") != 0) {
        printf("[M6DCCM FAIL] unknown GAUDI_M6_BLOCK '%s' (tpc | mme)\n", blk);
        return 1;
    }
    printf("[M6DCCM] context %s window %s block %s\n", ctx, win, blk);
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[M6DCCM FAIL] open\n");
        return 1;
    }
    // launcher arm: initialise the device through the real launch path before
    // any read. Null in the raw arm, so its ioctl sequence is unchanged.
    launcher * l = ctx_launcher ? m6_launcher_arm_init(fd) : nullptr;
    if (ctx_launcher && l == nullptr) {
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t cfg_base     = 0x1000007FF8000000ull;
    // h241: the default is h239's four dcore0 TPC QMANs. h244 adds the dcore0
    // MME QMAN ARC (cpu 31, scal_init_dccm_block 0x1000007FFC0C0000): its 64 KB
    // window carries the QMAN registers at +0xA000 and, at +0xB000, the MME
    // control block the raw-scal poll already reads through MME_BASE
    // (rung_mme_hello_mul). One block, same scan, same read-only path.
    uint64_t     dccm_base[4] = { 0x4000000ull, 0x4010000ull, 0x4020000ull, 0x4030000ull };
    uint32_t     qman_id[4]   = { 20, 24, 28, 32 };
    const char * blk_label[4] = { "tpc0", "tpc1", "tpc2", "tpc3" };
    int          blocks       = 4;
    if (blk_mme) {
        dccm_base[0] = 0x40C0000ull;  // ARC31 DCCM, relative to cfg_base
        qman_id[0]   = 16;            // GAUDI2_QID_DCORE0_MME_0_0
        blk_label[0] = "mme0";
        blocks       = 1;
    }
    if (blk_mme) {
        printf("[M6DCCM] dcore0 MME QMAN DCCM window: qid 16 (ARC31), base 0x40C0000, "
               "dwords +0x1480..+0x14c0\n");
    } else {
        printf("[M6DCCM] dcore0 TPC0-3 QMAN DCCM windows: qid 20/24/28/32, bases "
               "0x4000000/0x4010000/0x4020000/0x4030000, dwords +0x1480..+0x14c0\n");
    }
    int reads = 0;
    for (int b = 0; b < blocks; b++) {
        for (uint64_t off = 0x1480; off <= 0x14c0; off += 4) {
            const uint64_t addr  = cfg_base + dccm_base[b] + off;
            uint32_t       value = 0;
            const int      rc    = gaudi_cfg_read(fd, addr, &value) ? 0 : 1;
            printf("[M6DCCM] %s +0x%llx = 0x%08x (rc=%d)\n", blk_label[b], (unsigned long long) off,
                   value, rc);
            if (rc != 0) {
                printf("[M6DCCM FAIL] qid %u %s read 0x%llx rc=%d\n", qman_id[b], blk_label[b],
                       (unsigned long long) addr, rc);
                delete l;
                hlthunk_close(fd);
                return 1;
            }
            reads++;
        }
    }
    printf("[M6DCCM PASS] context %s: %d/%d reads rc=0\n", ctx, reads, blocks * 17);

    // ---- h236 control 1: positive control through the same READBLOCK path.
    // A known non-zero cfg dword (the signal_gaudi2 launch SOB) must move
    // 0x0 -> 0x1; if it does not, the scan's zeros are not evidence of zero.
    const bool pos_ok = m6_positive_control(fd);

    // ---- h236 control 2: full 0x8000-byte scan of each dcore0 TPC QMAN DCCM
    // block, in 4 KB READBLOCK chunks. 0x8000 / 0x1000 = 8 READBLOCK ioctls per
    // block and every chunk is well under the 16 KB HL_DEBUG_MAX_READ_BLOCK_SIZE
    // ceiling; cfg_base/dccm_base keep every address 4-byte aligned. Every
    // non-zero dword is printed with its offset, and each block reports a
    // non-zero count. An all-zero block is a result, not a failure — only a
    // failed read (rc != 0) or the positive control fails the rung.
    constexpr uint32_t SCAN_CHUNK = 4 * 1024;  // 4 KB = 1024 dwords, aligned
    static_assert(SCAN_CHUNK <= 16 * 1024, "READBLOCK ceiling");

    // h241: the h239 scan covered only the low DCCM window; the QMAN register
    // window starts at QMAN_DCCM_WINDOW and runs to the end of the 16-bit DCCM
    // offset space. Every address below is `base + offset` inside one block.
    constexpr uint32_t LOW_SCAN_BASE  = 0x0;
    constexpr uint32_t LOW_SCAN_BYTES = 0x8000;
    constexpr uint32_t QMAN_SCAN_BASE  = QMAN_DCCM_WINDOW;
    constexpr uint32_t QMAN_SCAN_BYTES = 0x10000u - QMAN_DCCM_WINDOW;  // 0x6000
    static_assert(LOW_SCAN_BASE + LOW_SCAN_BYTES <= 0x10000u, "low window inside the DCCM space");
    static_assert(QMAN_SCAN_BASE + QMAN_SCAN_BYTES == 0x10000u,
                  "qman window ends at the end of the 16-bit DCCM offset space");
    static_assert(LOW_SCAN_BYTES % SCAN_CHUNK == 0, "eight 4 KB chunks per block (low)");
    static_assert(QMAN_SCAN_BYTES % SCAN_CHUNK == 0, "six 4 KB chunks per block (qman)");

    struct scan_window {
        const char * name;
        uint32_t     base;
        uint32_t     bytes;
    };
    scan_window windows[2];
    int         num_windows = 0;
    if (win_low || win_both) {
        windows[num_windows++] = { "low", LOW_SCAN_BASE, LOW_SCAN_BYTES };
    }
    if (win_qman || win_both) {
        windows[num_windows++] = { "qman", QMAN_SCAN_BASE, QMAN_SCAN_BYTES };
    }

    // one non-zero counter per (window, block), as the h241 plan requires
    uint32_t scan_nonzero[2][4] = {};
    bool     scan_rc_ok         = gaudi_cfg_set_mode(fd);
    for (int w = 0; w < num_windows; w++) {
        const scan_window & sw = windows[w];
        printf("[M6DCCM SCAN] window %s: +0x%llx..+0x%llx per block in %u B chunks "
               "(%u READBLOCK ioctls/block)\n",
               sw.name, (unsigned long long) sw.base, (unsigned long long) (sw.base + sw.bytes - 4),
               SCAN_CHUNK, sw.bytes / SCAN_CHUNK);
        for (int b = 0; b < blocks; b++) {
            uint32_t ioctls = 0, bad = 0;
            for (uint32_t off = 0; off < sw.bytes; off += SCAN_CHUNK) {
                uint32_t       buf[SCAN_CHUNK / 4];
                const uint64_t addr = cfg_base + dccm_base[b] + sw.base + off;
                if (!gaudi_cfg_read_block(fd, addr, buf, SCAN_CHUNK)) {
                    printf("[M6DCCM SCAN] window %s %s +0x%llx READBLOCK rc!=0\n", sw.name, blk_label[b],
                           (unsigned long long) (sw.base + off));
                    bad++;
                    scan_rc_ok = false;
                    continue;
                }
                ioctls++;
                for (uint32_t i = 0; i < SCAN_CHUNK / 4; i++) {
                    if (buf[i] != 0) {
                        printf("[M6DCCM SCAN] window %s %s +0x%llx = 0x%08x\n", sw.name, blk_label[b],
                               (unsigned long long) (sw.base + off + 4 * i), buf[i]);
                        scan_nonzero[w][b]++;
                    }
                }
            }
            printf("[M6DCCM SCAN] window %s %s (+0x%llx..+0x%llx): %u non-zero dwords, "
                   "%u/%u chunks rc=0%s\n",
                   sw.name, blk_label[b], (unsigned long long) sw.base,
                   (unsigned long long) (sw.base + sw.bytes - 4), scan_nonzero[w][b], ioctls,
                   sw.bytes / SCAN_CHUNK, bad ? " [read errors]" : "");
        }
    }

    delete l;
    hlthunk_close(fd);
    printf("[M6DCCM SUMMARY] context %s window %s: positive control %s; read errors %s\n", ctx, win,
           pos_ok ? "PASS" : "FAIL", scan_rc_ok ? "none" : "present");
    for (int w = 0; w < num_windows; w++) {
        for (int b = 0; b < blocks; b++) {
            printf("[M6DCCM SUMMARY] window %s %s: %u non-zero dwords\n", windows[w].name, blk_label[b],
                   scan_nonzero[w][b]);
        }
    }
    return (pos_ok && scan_rc_ok) ? 0 : 1;
}

// ⓜ q8_perf — Q8_0 GEMV with the int8 MAC, lanes = rows (K8a).
//
// Times `gemv_q8_0_lanes` against the same shapes as gemv_perf so the integer
// path can be judged on silicon: it is the first kernel here that is not
// instruction-bound by 64-lane f32 MACs. Weight bytes = N*K int8 + N*(K/32)
// fp16 scales.
//
// The staged weights are dummy but *index-correct*: w_q holds
// ((row*3 + k*5) & 0x7f) in the row-INTERLEAVED order the kernel assumes, and
// one launch is spot-checked against the host sum, so a broken mapping cannot
// post a number (the K5 lesson).
//
//   GAUDI_Q8_K / GAUDI_Q8_N   shape (default 14336 / 4096)
//   GAUDI_Q8_RUNS             timed runs (default 30)
// ⓜ q8_ab — run the shipped Q8 GEMV and the split-K one against the SAME
// weight planes in the SAME process, and diff their outputs row by row.
//
// This exists because the card disagreed with both host oracles on split-K
// (h4-oracle-notes §23.3) and neither of the obvious tools can localise it:
// `q8_perf`'s fixture fails on the *shipped* kernel at small shapes (stopwatch,
// not golden), and `GGML_GAUDI_DUMP_GEMV` compares two runs whose inputs
// test-backend-ops randomises. So this rung owns its fixture and its reference:
//
//   x_q[k]        = (k % 7) - 3          (varies with k, |q| <= 3)
//   w(row, k)     = ((row + k) % 5) - 2  (varies with row and k, |w| <= 2)
//   every scale   = 1.0                  (exact in fp16 and f32)
//   -> ref[row]   = sum_k x_q[k] * w(row, k)
//
// Small integers keep the whole thing exact, so a mismatch is arithmetic or
// layout, never rounding. The split-K partials are summed here (host side), so
// the reduce kernel is out of the picture as well.
//
//   GAUDI_Q8_K / GAUDI_Q8_N   shape (default 256 / 512)
//   GAUDI_Q8_SPLITK           slices (default 4)
int rung_q8_ab() {
    const uint32_t k = gemv_env_u32("GAUDI_Q8_K", 256);
    const uint32_t n = gemv_env_u32("GAUDI_Q8_N", 512);
    const uint32_t S = gemv_env_u32("GAUDI_Q8_SPLITK", 4);
    if (k == 0 || n == 0 || k % 32 != 0 || n % 256 != 0 || S == 0 || S > 16) {
        printf("[Q8 AB FAIL] bad shape K=%u (%%32) N=%u (%%256) S=%u\n", k, n, S);
        return 1;
    }
    const uint32_t nb = k / 32;

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[Q8 AB FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);  // one launch at a time

    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[Q8 AB FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint64_t xq_bytes = k, xd_bytes = (uint64_t) nb * 4;
    const uint64_t wq_bytes = (uint64_t) n * k, wd_bytes = (uint64_t) n * nb * 2;
    const uint64_t o_bytes = (uint64_t) n * 4, p_bytes = (uint64_t) n * S * 4;
    uint64_t       xq_va = 0, xd_va = 0, wq_va = 0, wd_va = 0, o_va = 0, p_va = 0;
    {
        const uint64_t sizes[6] = { xq_bytes, xd_bytes, wq_bytes, wd_bytes, o_bytes, p_bytes };
        uint64_t *     vas[6]   = { &xq_va, &xd_va, &wq_va, &wd_va, &o_va, &p_va };
        for (int i = 0; i < 6; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[Q8 AB FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    // fixture + repack (the same 4-way permutation the host uses)
    std::vector<int8_t>   xq(k);
    std::vector<float>    xd(nb, 1.0f);
    std::vector<int8_t>   wq((size_t) n * k, 0);
    std::vector<uint16_t> wd((size_t) n * nb, 0x3C00);  // fp16 1.0
    std::vector<float>    out(n, 0.0f), part((size_t) n * S, 0.0f);
    for (uint32_t kk = 0; kk < k; kk++) {
        xq[kk] = (int8_t) ((kk % 7) - 3);
    }
    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256;
        const uint32_t pos = 4 * ((row % 256) & 63) + 2 * (((row % 256) >> 7) & 1) + (((row % 256) >> 6) & 1);
        for (uint32_t kk = 0; kk < k; kk++) {
            wq[(size_t) kk * n + blk * 256 + pos] = (int8_t) (((row + kk) % 5) - 2);
        }
    }

    if (!s.copy_h2d_direct(xq_va, xq.data(), xq_bytes) || !s.copy_h2d_direct(xd_va, xd.data(), xd_bytes) ||
        !s.copy_h2d_direct(wq_va, wq.data(), wq_bytes) || !s.copy_h2d_direct(wd_va, wd.data(), wd_bytes)) {
        printf("[Q8 AB FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[Q8 AB FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    // 1) shipped kernel -> out
    gaudi_launch_desc d = {};
    d.kernel_name    = "ggml_gemv_q8_0_lanes";
    d.index_space[0] = n / 256;
    d.index_space[1] = 1;
    d.tensors[0]     = { xq_va, { k, 1, 0, 0, 0 }, 1, {} };
    d.tensors[1]     = { xd_va, { nb, 1, 0, 0, 0 }, 4, {} };
    d.tensors[2]     = { wq_va, { n * k, 0, 0, 0, 0 }, 1, {} };
    d.tensors[3]     = { wd_va, { n, nb, 0, 0, 0 }, 2, {} };
    d.tensors[4]     = { o_va, { n, 1, 0, 0, 0 }, 4, {} };
    d.n_inputs       = 4;
    d.n_outputs      = 1;
    if (l->launch(d) != 0 || !s.copy_d2h_direct(out.data(), o_va, o_bytes)) {
        printf("[Q8 AB FAIL] shipped launch/readback\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }

    // 2) split-K kernel -> partials (same planes)
    gaudi_launch_desc p = {};
    static char       pname[40];
    snprintf(pname, sizeof(pname), "ggml_gemv_q8_0_lanes_splitk%u", S);
    p.kernel_name    = pname;
    p.index_space[0] = (n / 256) * S;
    p.index_space[1] = 1;
    p.tensors[0]     = { xq_va, { k, 1, 0, 0, 0 }, 1, {} };
    p.tensors[1]     = { xd_va, { nb, 1, 0, 0, 0 }, 4, {} };
    p.tensors[2]     = { wq_va, { n * k, 0, 0, 0, 0 }, 1, {} };
    p.tensors[3]     = { wd_va, { n, nb, 0, 0, 0 }, 2, {} };
    p.tensors[4]     = { p_va, { n, S, 1, 0, 0 }, 4, {} };
    p.n_inputs       = 4;
    p.n_outputs      = 1;
    p.parts_hint     = 24;
    if (l->launch(p) != 0 || !s.copy_d2h_direct(part.data(), p_va, p_bytes)) {
        printf("[Q8 AB FAIL] split-K launch/readback\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }

    // 2b) the reduce kernel on the device (the A/B above sums on the host, so
    // it cannot see a broken reduce -- which is the remaining suspect)
    std::vector<float> out2(n, 0.0f);
    if (!s.copy_h2d_direct(p_va, part.data(), p_bytes)) {
        printf("[Q8 AB FAIL] restage partials\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }
    gaudi_launch_desc r = {};
    r.kernel_name    = "ggml_reduce_splitk";
    r.index_space[0] = (n + 63) / 64;
    r.index_space[1] = 1;
    r.tensors[0]     = { p_va, { n, S, 1, 0, 0 }, 4, {} };
    r.tensors[1]     = { o_va, { n, 1, 0, 0, 0 }, 4, {} };
    r.n_inputs       = 1;
    r.n_outputs      = 1;
    r.parts_hint     = 24;
    if (l->launch(r) != 0 || !s.copy_d2h_direct(out2.data(), o_va, o_bytes)) {
        printf("[Q8 AB FAIL] reduce launch/readback\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }

    // 2c) the dispatch puts the partials in l->scratch(), not a dedicated
    // allocation -- repeat the split-K + reduce through scratch. If this is the
    // step that breaks, the difference is the buffer, not the kernels.
    std::vector<float> out3(n, 0.0f);
    {
        const uint64_t p2 = l->scratch((size_t) n * S * sizeof(float));
        if (p2 == 0) {
            printf("[Q8 AB] scratch unavailable, skipping the scratch variant\n");
        } else {
            p.tensors[4] = { p2, { n, S, 1, 0, 0 }, 4, {} };
            if (l->launch(p) != 0) {
                printf("[Q8 AB FAIL] scratch split-K launch\n");
                delete l;
                hlthunk_close(fd);
                return 1;
            }
            r.tensors[0] = { p2, { n, S, 1, 0, 0 }, 4, {} };
            if (l->launch(r) != 0 || !s.copy_d2h_direct(out3.data(), o_va, o_bytes)) {
                printf("[Q8 AB FAIL] scratch reduce launch/readback\n");
                delete l;
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    // 3) diff: shipped vs the host sum of the partials, both against ref
    uint32_t bad_ab = 0, bad_ref = 0, shown = 0;
    for (uint32_t row = 0; row < n; row++) {
        double sum = 0.0;
        for (uint32_t sl = 0; sl < S; sl++) {
            sum += part[(size_t) sl * n + row];
        }
        // reference read from the plane we actually staged (same bytes the
        // kernel sees), not from the fixture formula -- a formula that drifts
        // from the packing makes the *reference* wrong, which is exactly what
        // the first version of this rung did
        double ref = 0.0;
        const uint32_t rblk = row / 256;
        const uint32_t rpos = 4 * ((row % 256) & 63) + 2 * (((row % 256) >> 7) & 1) + (((row % 256) >> 6) & 1);
        for (uint32_t kk = 0; kk < k; kk++) {
            ref += (double) xq[kk] * (double) wq[(size_t) kk * n + rblk * 256 + rpos];
        }
        const bool bad_a = fabs(out[row] - sum) > 1e-3;
        const bool bad_r = fabs(out[row] - ref) > 1e-3 || fabs(out2[row] - ref) > 1e-3 ||
                           fabs(out3[row] - ref) > 1e-3;
        bad_ab += bad_a;
        bad_ref += bad_r;
        if ((bad_a || bad_r) && shown < 6) {
            printf("[Q8 AB] row %u: shipped %.4f | partials-sum %.4f | reduce %.4f | ref %.4f | slices", row,
                   out[row], sum, out2[row], ref);
            for (uint32_t sl = 0; sl < S; sl++) {
                printf(" %.4f", part[(size_t) sl * n + row]);
            }
            printf("\n");
            shown++;
        }
    }
    printf("[Q8 AB] K=%u N=%u S=%u: shipped-vs-splitK mismatches %u/%u, shipped-vs-ref %u/%u\n", k, n, S,
           bad_ab, n, bad_ref, n);
    delete l;
    hlthunk_close(fd);
    printf("[Q8 AB %s]\n", (bad_ab == 0 && bad_ref == 0) ? "PASS" : "FAIL");
    return (bad_ab == 0 && bad_ref == 0) ? 0 : 1;
}

// copy_ab — h299: the packed conv-state copy against the shipped current form
// at the real decode shape. Both descriptors are exactly what gaudi-ops.cpp
// builds (the packed one for $GGML_GAUDI_CPY_PACKED=1): the source is the
// concat VIEW (base one element in, row stride 4), the destination the dense
// {3C, S} cache row. The outputs are compared element-wise to each other and
// to a host reference, then both arms are timed over GAUDI_CPY_ITERS launches.
//
//   GAUDI_CPY_C       conv channels (default 10240; must be a multiple of 16)
//   GAUDI_CPY_S       sequences (default 1)
//   GAUDI_CPY_ITERS   timed launches per arm (default 50)
//
// PASS: both outputs bit-identical to the reference AND packed wall < current
// wall (same binary, same container, same buffers).
int rung_copy_ab() {
    const uint32_t c = gemv_env_u32("GAUDI_CPY_C", 10240);
    const uint32_t s = gemv_env_u32("GAUDI_CPY_S", 1);
    const uint32_t iters = gemv_env_u32("GAUDI_CPY_ITERS", 50);
    const uint32_t k1 = 3;  // decode: conv_kernel_size - 1
    if (c == 0 || c % 16 != 0 || s == 0) {
        printf("[COPY AB FAIL] bad shape C=%u (%%16) S=%u\n", c, s);
        return 1;
    }
    const size_t src_n = (size_t) 4 * c * s;  // dense concat plane per seq
    const size_t dst_n = (size_t) k1 * c * s;
    const size_t src_bytes = src_n * sizeof(float);
    const size_t dst_bytes = dst_n * sizeof(float);

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[COPY AB FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);  // one launch at a time

    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        printf("[COPY AB FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    uint64_t src_va = 0, cur_va = 0, packed_va = 0;
    {
        const uint64_t sizes[3] = { src_bytes, dst_bytes, dst_bytes };
        uint64_t *     vas[3]   = { &src_va, &cur_va, &packed_va };
        for (int i = 0; i < 3; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[COPY AB FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    // injective exact values; the reference is read back from the staged plane,
    // not a formula, so a fixture drift cannot make the *reference* wrong.
    std::vector<float> src(src_n), ref(dst_n, 0.0f);
    for (size_t e = 0; e < src_n; e++) {
        src[e] = (float) (e % 100003) * 0.5f + (float) (e / 100003) * 7.0f;
    }
    // ref[3c+k] = conv_input[4c+1+k] per sequence
    for (uint32_t i2 = 0; i2 < s; i2++) {
        for (uint32_t ch = 0; ch < c; ch++) {
            for (uint32_t k = 0; k < k1; k++) {
                ref[(size_t) i2 * k1 * c + (size_t) k1 * ch + k] =
                    src[(size_t) i2 * 4 * c + 4 * ch + 1 + k];
            }
        }
    }
    if (!sess.copy_h2d_direct(src_va, src.data(), src_bytes)) {
        printf("[COPY AB FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[COPY AB FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint32_t dim2 = s > 1 ? s : 0;
    gaudi_launch_desc cur = {};
    cur.kernel_name    = "ggml_copy_f32";
    cur.index_space[0] = (k1 + 63) / 64;
    cur.index_space[1] = c;
    cur.index_space[2] = s;
    cur.tensors[0] = { src_va + 4, { k1, c, dim2, 0, 0 }, 4, {} };
    cur.tensors[0].strides[0] = 1;
    cur.tensors[0].strides[1] = 4;  // conv_input->nb[1] / es
    if (s > 1) {
        cur.tensors[0].strides[2] = 4 * c;
    }
    cur.tensors[1] = { cur_va, { k1, c, dim2, 0, 0 }, 4, {} };
    cur.tensors[1].strides[0] = 1;
    cur.tensors[1].strides[1] = k1;
    if (s > 1) {
        cur.tensors[1].strides[2] = k1 * c;
    }
    cur.n_inputs  = 1;
    cur.n_outputs = 1;

    gaudi_launch_desc pk = {};
    // h325: the packed arm's ELF can be swapped by name (the loader strips the
    // ggml_ prefix and opens <base>_gaudi2.o from GGML_GAUDI_KERNEL_PATH).
    // h440 exemption: this read is deliberately NOT validated to a default.
    // The shipped dispatch (gaudi-ops.cpp desc_copy_packed) refuses an unknown
    // name and falls back to the shipped body because a wrong body there is a
    // silent wrong answer. Here the rung exists to measure a named ELF, so an
    // unknown name must surface as the loader's "kernel ELF not found" error
    // instead of being replaced by a different body mid-A/B.
    const char * pk_kernel = getenv("GGML_GAUDI_CPY_PACKED_KERNEL");
    pk.kernel_name    = (pk_kernel != nullptr && pk_kernel[0] != '\0')
                            ? pk_kernel : "ggml_copy_packed_f32";
    pk.index_space[0] = c / 16;
    pk.index_space[1] = 1;
    pk.index_space[2] = s;
    pk.tensors[0] = { src_va + 4, { 4 * c - 1, 1, dim2, 0, 0 }, 4, {} };
    pk.tensors[0].strides[0] = 1;
    pk.tensors[0].strides[1] = 1;
    if (s > 1) {
        pk.tensors[0].strides[2] = 4 * c;
    }
    pk.tensors[1] = { packed_va, { k1 * c, 1, dim2, 0, 0 }, 4, {} };
    pk.tensors[1].strides[0] = 1;
    pk.tensors[1].strides[1] = 1;
    if (s > 1) {
        pk.tensors[1].strides[2] = k1 * c;
    }
    pk.n_inputs  = 1;
    pk.n_outputs = 1;

    // h299 seam-liveness: print the descriptor each arm launches, in the form
    // the hlthunk launcher builds it (make_tensor/make_tensor_strided) with the
    // base VA zeroed so the hash is the FORM, not the buffer identity. The OFF
    // arm must read as today's current-form descriptor; the ON arm as the
    // packed one.
    {
        const char * seam = getenv("GGML_GAUDI_CPY_PACKED");
        auto form_md5 = [](const gaudi_tensor_view & v, char out[33]) {
            const bool strided = v.strides[0] != 0 || v.strides[1] != 0 || v.strides[2] != 0 ||
                                 v.strides[3] != 0 || v.strides[4] != 0;
            tpc::tensor_desc td = strided
                                      ? tpc::make_tensor_strided(v.device_addr, v.dims, v.strides,
                                                                 v.element_size)
                                      : tpc::make_tensor(v.device_addr, v.dims, v.element_size,
                                                         v.padding_value);
            td.base_addr_lo = 0;
            td.base_addr_hi = 0;
            ecb::md5_hex((const uint8_t *) &td, sizeof(td), out);
        };
        auto dump = [&](const char * arm, const gaudi_launch_desc & d) {
            char h0[33], h1[33];
            form_md5(d.tensors[0], h0);
            form_md5(d.tensors[1], h1);
            printf("[COPY DESC] seam=%s arm=%s kernel=%s space={%u,%u,%u} t0_md5=%s t1_md5=%s\n",
                   (seam != nullptr && seam[0] != '\0') ? "ON" : "OFF", arm, d.kernel_name,
                   d.index_space[0], d.index_space[1], d.index_space[2], h0, h1);
            printf("[COPY DESC]   %s t0 dims={%u,%u,%u,%u,%u} strides={%u,%u,%u,%u,%u} es=%u\n", arm,
                   d.tensors[0].dims[0], d.tensors[0].dims[1], d.tensors[0].dims[2],
                   d.tensors[0].dims[3], d.tensors[0].dims[4], d.tensors[0].strides[0],
                   d.tensors[0].strides[1], d.tensors[0].strides[2], d.tensors[0].strides[3],
                   d.tensors[0].strides[4], d.tensors[0].element_size);
            printf("[COPY DESC]   %s t1 dims={%u,%u,%u,%u,%u} strides={%u,%u,%u,%u,%u} es=%u\n", arm,
                   d.tensors[1].dims[0], d.tensors[1].dims[1], d.tensors[1].dims[2],
                   d.tensors[1].dims[3], d.tensors[1].dims[4], d.tensors[1].strides[0],
                   d.tensors[1].strides[1], d.tensors[1].strides[2], d.tensors[1].strides[3],
                   d.tensors[1].strides[4], d.tensors[1].element_size);
        };
        dump("current", cur);
        dump("packed", pk);
    }

    // h325 GAUDI_CPY_SQZPRB=1: ONE packed-arm submit at the h314 shape
    // (C=16, S=1), destination pre-filled with a NaN sentinel and the source
    // staged as a distinct ramp. Read back immediately, print the 48 words and
    // classify each as sentinel / ramp / other. No current-arm launch, no
    // timing loops, no second submit: an h314-shaped wedge is fatal.
    if (gemv_env_u32("GAUDI_CPY_SQZPRB", 0) != 0) {
        if (c != 16 || s != 1) {
            printf("[COPY SQZPRB FAIL] requires GAUDI_CPY_C=16 GAUDI_CPY_S=1 (got C=%u S=%u)\n",
                   c, s);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        const uint32_t sentinel = 0x7FC0BEEFu;  // quiet-NaN payload, memcmp-visible
        std::vector<uint32_t> sent_host(dst_n, sentinel);
        if (!sess.copy_h2d_direct(packed_va, sent_host.data(), dst_bytes)) {
            printf("[COPY SQZPRB FAIL] sentinel staging\n");
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        const int    lrc = l->launch(pk);
        std::vector<uint32_t> got(dst_n, 0);
        const bool   rb  = sess.copy_d2h_direct(got.data(), packed_va, dst_bytes);
        printf("[COPY SQZPRB] kernel=%s launch_rc=%d readback=%s words=%zu\n",
               pk.kernel_name, lrc, rb ? "ok" : "FAILED", dst_n);
        size_t nsent = 0, nramp = 0, nother = 0;
        for (size_t e = 0; e < dst_n; e++) {
            const uint32_t w    = got[e];
            const char *   tag  = "OTHER";
            int            src_hit = -1;
            if (w == sentinel) {
                nsent++;
                tag = "SENTINEL";
            } else {
                for (size_t j = 0; j < src_n; j++) {
                    uint32_t ww;
                    memcpy(&ww, &src[j], sizeof(ww));
                    if (ww == w) {
                        src_hit = (int) j;
                        break;
                    }
                }
                if (src_hit >= 0) {
                    nramp++;
                    tag = "RAMP";
                } else {
                    nother++;
                }
            }
            if (src_hit >= 0) {
                printf("[COPY SQZPRB] dst[%zu] = 0x%08x  %s src[%d]\n", e, w, tag, src_hit);
            } else {
                printf("[COPY SQZPRB] dst[%zu] = 0x%08x  %s\n", e, w, tag);
            }
        }
        printf("[COPY SQZPRB] verdict: sentinel %zu/%zu, ramp %zu, other %zu -> %s\n",
               nsent, dst_n, nramp, nother,
               nsent == dst_n ? "store never executed (sentinel intact)" :
               (nramp == dst_n ? "values present from the ramp" :
                (nramp > 0 ? "values present but shifted/permuted (mask or coordinate)" :
                 "values present but not from the ramp (source descriptor)")));
        delete l;
        hlthunk_close(fd);
        return (lrc == 0 && rb) ? 0 : 1;
    }

    // 1) one launch per arm + readback + element-wise compare
    std::vector<float> got_cur(dst_n, 0.0f), got_packed(dst_n, 0.0f);
    if (l->launch(cur) != 0 || !sess.copy_d2h_direct(got_cur.data(), cur_va, dst_bytes)) {
        printf("[COPY AB FAIL] current launch/readback\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }
    if (l->launch(pk) != 0 || !sess.copy_d2h_direct(got_packed.data(), packed_va, dst_bytes)) {
        printf("[COPY AB FAIL] packed launch/readback\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }
    uint32_t bad_cur = 0, bad_packed = 0, shown = 0;
    for (size_t e = 0; e < dst_n; e++) {
        if (memcmp(&got_cur[e], &ref[e], sizeof(float)) != 0) {
            bad_cur++;
        }
        if (memcmp(&got_packed[e], &ref[e], sizeof(float)) != 0) {
            bad_packed++;
        }
        if ((memcmp(&got_cur[e], &ref[e], sizeof(float)) != 0 ||
             memcmp(&got_packed[e], &ref[e], sizeof(float)) != 0) && shown < 6) {
            printf("[COPY AB] elem %zu: cur %.9g | packed %.9g | ref %.9g\n", e, got_cur[e],
                   got_packed[e], ref[e]);
            shown++;
        }
    }

    // 2) wall time: WARM one launch per arm, then ITERS with one sync at the end
    l->launch(cur);
    l->launch(pk);
    l->synchronize();
    double us_cur = 0.0, us_packed = 0.0;
    {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < iters; i++) {
            l->launch(cur);
        }
        l->synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        us_cur = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

        const auto t2 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < iters; i++) {
            l->launch(pk);
        }
        l->synchronize();
        const auto t3 = std::chrono::steady_clock::now();
        us_packed = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
    }

    printf("[COPY AB] K1=%u C=%u S=%u items cur=%u packed=%u: cur %.2f us, packed %.2f us "
           "(packed %.2fx of current); mismatches cur %u/%zu packed %u/%zu\n",
           k1, c, s, (k1 + 63) / 64 * c * s, (c / 16) * s, us_cur, us_packed,
           us_packed > 0.0 ? us_cur / us_packed : 0.0, bad_cur, dst_n, bad_packed, dst_n);
    const bool pass = bad_cur == 0 && bad_packed == 0 && us_packed < us_cur;
    delete l;
    hlthunk_close(fd);
    printf("[COPY AB %s]\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// quant_probe — K46 item 0: the affine activation quantizer's output planes from
// two ELFs. The same descriptor is launched through two kernel directories
// ($GGML_GAUDI_KERNEL_PATH is read by the loader at each upload), and x_q / x_d /
// x_s are memcmp'd byte for byte. The fixture is deterministic plus adversarial
// — zero blocks, huge and denormal magnitudes, RHNE .5 ties, +-equal maxima and
// a max-position sweep — so a change in which lane carries the broadcast shows
// up in the bytes, not just in NMSE.
//
//   GAUDI_QUANT_K         K (default 1024; a multiple of 32; 288 exercises the
//                         short last item)
//   GAUDI_QUANT_N         columns (default 1)
//   GAUDI_QUANT_BASE_DIR  dir holding quantize_q8_1s_gaudi2.o (the parent kernel)
//   GAUDI_QUANT_NEW_DIR   dir holding quantize_q8_1s_gaudi2.o (the new kernel)
// Both dirs also need tpc_func_lut32.bin: the kernel's v_reciprocal_f32 lowers
// to lookup_1c/2c, so the launch must stage the function LUTs.
int rung_quant_probe() {
    const uint32_t k        = gemv_env_u32("GAUDI_QUANT_K", 1024);
    const uint32_t n        = gemv_env_u32("GAUDI_QUANT_N", 1);
    const char *   base_dir = getenv("GAUDI_QUANT_BASE_DIR");
    const char *   new_dir  = getenv("GAUDI_QUANT_NEW_DIR");
    if (k == 0 || n == 0 || k % 32 != 0 || base_dir == nullptr || new_dir == nullptr) {
        printf("[QUANT PROBE FAIL] need K%%32==0, N>0, GAUDI_QUANT_BASE_DIR, GAUDI_QUANT_NEW_DIR\n");
        return 1;
    }
    const uint32_t nb       = k / 32;
    const uint64_t x_bytes  = (uint64_t) k * n * 4;
    const uint64_t xq_bytes = (uint64_t) k * n;
    const uint64_t xd_bytes = (uint64_t) nb * n * 4;
    const uint64_t xs_bytes = xd_bytes;

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[QUANT PROBE FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);  // one launch at a time
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[QUANT PROBE FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    uint64_t x_va = 0, xq_va = 0, xd_va = 0, xs_va = 0;
    {
        const uint64_t sizes[4] = { x_bytes, xq_bytes, xd_bytes, xs_bytes };
        uint64_t *     vas[4]   = { &x_va, &xq_va, &xd_va, &xs_va };
        for (int i = 0; i < 4; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[QUANT PROBE FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    // fixture: element (kk,c) is at c*K + kk (dim0 = K is the contiguous axis)
    std::vector<float> x((size_t) k * n);
    uint32_t           rng = 0x12345678u;
    for (auto & v : x) {
        rng = rng * 1664525u + 1013904223u;
        v   = ((float) (int32_t) (rng >> 9) - (float) (1 << 22)) / (float) (1 << 18);
    }
    for (uint32_t c = 0; c < n; c++) {
        for (uint32_t b = 0; b < nb; b++) {
            float * blk = &x[(size_t) c * k + (size_t) b * 32];
            switch (b % 8) {
                case 0:  // amax 0 -> d 0, q 0
                    for (int i = 0; i < 32; i++) blk[i] = 0.0f;
                    break;
                case 1:  // huge amax against a tiny floor
                    for (int i = 0; i < 32; i++) blk[i] = 1e-30f;
                    blk[7] = 1e30f;
                    break;
                case 2:  // x/63 = exactly .5 (RHNE tie)
                    for (int i = 0; i < 32; i++) blk[i] = 31.5f;
                    break;
                case 3:  // denormals
                    for (int i = 0; i < 32; i++) blk[i] = 1e-40f;
                    blk[19] = -1e-38f;
                    break;
                case 4:  // +- equal magnitudes in |x|
                    for (int i = 0; i < 32; i++) blk[i] = (i % 2) ? 7.0f : -7.0f;
                    break;
                case 5:  // max position sweep, low half
                    for (int i = 0; i < 32; i++) blk[i] = 1.0f;
                    blk[(b * 7) % 32] = 100.0f;
                    break;
                case 6:  // max position sweep, high half, negative
                    for (int i = 0; i < 32; i++) blk[i] = 2.0f;
                    blk[16 + (b % 16)] = -50.0f;
                    break;
                default:
                    break;
            }
        }
    }
    if (!s.copy_h2d_direct(x_va, x.data(), x_bytes)) {
        printf("[QUANT PROBE FAIL] staging x\n");
        hlthunk_close(fd);
        return 1;
    }

    auto fnv = [](const void * p, size_t len) {
        const uint8_t * b = (const uint8_t *) p;
        uint64_t        h = 1469598103934665603ull;
        for (size_t i = 0; i < len; i++) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
        return h;
    };

    std::vector<int8_t> q0(xq_bytes), q1(xq_bytes);
    std::vector<float>  d0((size_t) nb * n), d1((size_t) nb * n);
    std::vector<float>  s0((size_t) nb * n), s1((size_t) nb * n);

    auto run = [&](const char * dir, std::vector<int8_t> & q, std::vector<float> & d,
                   std::vector<float> & sm) -> bool {
        setenv("GGML_GAUDI_KERNEL_PATH", dir, 1);
        launcher * l = create_hlthunk_launcher(fd);
        if (l == nullptr) {
            printf("[QUANT PROBE FAIL] launcher for %s\n", dir);
            return false;
        }
        gaudi_launch_desc dsc = {};
        dsc.kernel_name    = "ggml_quantize_q8_1s";
        dsc.index_space[0] = (nb + 7) / 8;
        dsc.index_space[1] = n;
        dsc.tensors[0]     = { x_va, { k, n, 0, 0, 0 }, 4, {} };
        dsc.tensors[1]     = { xq_va, { k, n, 0, 0, 0 }, 1, {} };
        dsc.tensors[2]     = { xd_va, { nb, n, 0, 0, 0 }, 4, {} };
        dsc.tensors[3]     = { xs_va, { nb, n, 0, 0, 0 }, 4, {} };
        dsc.n_inputs       = 1;
        dsc.n_outputs      = 3;
        const bool ok = l->launch(dsc) == 0 && s.copy_d2h_direct(q.data(), xq_va, xq_bytes) &&
                        s.copy_d2h_direct(d.data(), xd_va, xd_bytes) &&
                        s.copy_d2h_direct(sm.data(), xs_va, xs_bytes);
        delete l;
        return ok;
    };

    if (!run(base_dir, q0, d0, s0)) {
        printf("[QUANT PROBE FAIL] parent launch (%s)\n", base_dir);
        hlthunk_close(fd);
        return 1;
    }
    if (!run(new_dir, q1, d1, s1)) {
        printf("[QUANT PROBE FAIL] new launch (%s)\n", new_dir);
        hlthunk_close(fd);
        return 1;
    }

    size_t bad_q = 0, bad_d = 0, bad_s = 0, first = (size_t) -1;
    for (size_t i = 0; i < (size_t) xq_bytes; i++) {
        if (q0[i] != q1[i]) {
            bad_q++;
            if (first == (size_t) -1) {
                first = i;
            }
        }
    }
    for (size_t i = 0; i < (size_t) nb * n; i++) {
        if (memcmp(&d0[i], &d1[i], 4) != 0) bad_d++;
        if (memcmp(&s0[i], &s1[i], 4) != 0) bad_s++;
    }
    printf("[QUANT PROBE] K=%u N=%u nb=%u items=%u: x_q %llu/%llu differ, x_d %llu/%llu, x_s %llu/%llu\n", k, n,
           nb, (nb + 7) / 8, (unsigned long long) bad_q, (unsigned long long) xq_bytes,
           (unsigned long long) bad_d, (unsigned long long) nb * n, (unsigned long long) bad_s,
           (unsigned long long) nb * n);
    printf("[QUANT PROBE] hashes parent q=%016llx d=%016llx s=%016llx | new q=%016llx d=%016llx s=%016llx\n",
           (unsigned long long) fnv(q0.data(), xq_bytes), (unsigned long long) fnv(d0.data(), d0.size() * 4),
           (unsigned long long) fnv(s0.data(), s0.size() * 4), (unsigned long long) fnv(q1.data(), xq_bytes),
           (unsigned long long) fnv(d1.data(), d1.size() * 4), (unsigned long long) fnv(s1.data(), s1.size() * 4));
    if (first != (size_t) -1) {
        printf("[QUANT PROBE] first x_q diff at %llu: parent %d new %d\n", (unsigned long long) first,
               (int) q0[first], (int) q1[first]);
    }
    hlthunk_close(fd);
    const bool pass = bad_q == 0 && bad_d == 0 && bad_s == 0;
    printf("[QUANT PROBE %s]\n", pass ? "PASS — planes byte-identical" : "FAIL — planes differ");
    return pass ? 0 : 1;
}

// ⓜ fattn_kv — how long a KV axis can the decode FA kernel survive?
//
// The 2026-10-30 perf-suite fault (h11 item 0) is `DCORE0_TPC0_AXI_ERR_RSP:
// tpc_hbw_rresp_err` inside flash_attn_ext_f32. The claim trace and the
// dispatch trace together close the two easy explanations: at claim time there
// is no buffer at all (`supports_op` runs before allocation), and at dispatch
// the descriptor is faithful (k dims {64, 8, n_kv}, strides {1, 64*n_kv, 64},
// highest legal index exactly `ggml_nbytes`) inside a 256 MB device buffer that
// starts at the descriptor's own base. So the fault is the kernel or the
// hardware on a long KV axis — and the perf suite's fixed shapes (8192 / 16384 /
// 32768 / 65536) cannot bisect it.
//
// This rung owns its fixture and its reference. One n_kv per process on
// purpose: a fault resets the device, so a sweep has to be driven from the
// shell (`for kv in ...; do GAUDI_FA_KV=$kv ./gaudi-bringup fattn_kv; done`).
//
//   GAUDI_FA_KV      KV rows      (default 65536)
//   GAUDI_FA_NHK     KV heads     (default 8)
//   GAUDI_FA_GQA     q heads per KV head (default 1)
//   GAUDI_FA_DK      head dim     (default 64; 128 / 256 exercise the wide
//                    forms — qwen35's key_length is 256)
//   GAUDI_FA_NT      q tokens     (default 1; > 1 is the prefill path, with a
//                    causal frontier per token and a per-token mask row)
//   GAUDI_FA_MROWS   1 = broadcast one mask row over every token
//   GAUDI_FA_VERIFY  1 = compare against the host reference (default: on for
//                    n_kv <= 16384, off above — the reference is O(n_kv) host
//                    work per (head, token) and a long-axis run only needs
//                    "no fault")
int rung_fattn_kv() {
    const uint32_t kv  = gemv_env_u32("GAUDI_FA_KV", 65536);
    const uint32_t nhk = gemv_env_u32("GAUDI_FA_NHK", 8);
    const uint32_t gqa = gemv_env_u32("GAUDI_FA_GQA", 1);
    const uint32_t dk  = gemv_env_u32("GAUDI_FA_DK", 64);
    const uint32_t nt  = gemv_env_u32("GAUDI_FA_NT", 1);
    const uint32_t mrows = gemv_env_u32("GAUDI_FA_MROWS", nt);
    if (kv == 0 || nhk == 0 || gqa == 0 || kv > (1u << 22) || nt == 0 || nt > kv ||
        (mrows != 1 && mrows != nt) ||
        (dk != 64 && dk != 128 && dk != 256)) {
        printf("[FA KV FAIL] bad shape kv=%u nhk=%u gqa=%u dk=%u nt=%u mrows=%u\n", kv, nhk, gqa, dk, nt,
               mrows);
        return 1;
    }
    const uint32_t nq     = nhk * gqa;
    const bool     verify = gemv_env_u32("GAUDI_FA_VERIFY", kv <= 16384 ? 1 : 0) != 0;

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[FA KV FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);  // one launch at a time

    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[FA KV FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint64_t q_bytes  = (uint64_t) dk * nt * nq * 4;
    const uint64_t kv_bytes = (uint64_t) dk * nhk * kv * 2;  // one of K / V
    const uint64_t m_bytes  = (uint64_t) kv * mrows * 2;
    const uint64_t o_bytes  = q_bytes;
    uint64_t       q_va = 0, k_va = 0, v_va = 0, m_va = 0, sc_va = 0, o_va = 0;
    {
        const uint64_t sizes[6] = { q_bytes, kv_bytes, kv_bytes, m_bytes, 4, o_bytes };
        uint64_t *     vas[6]   = { &q_va, &k_va, &v_va, &m_va, &sc_va, &o_va };
        for (int i = 0; i < 6; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[FA KV FAIL] DRAM alloc %d (%llu B)\n", i, (unsigned long long) sizes[i]);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    // Fixture: a deterministic LCG, quantized to f16 (the reference reads the
    // same bits). Pseudo-random on purpose — a *structured* pattern is wrong
    // here. With v derived from a flat index and rows advancing that index by
    // dk, any short period makes the softmax-weighted average cancel, the
    // reference lands near 1e-5, and an absolute miss of 2e-5 reads as a 15 %
    // NMSE at kv=16384 while being noise. Measured, 2026-10-31.
    std::vector<float>    q((size_t) dk * nt * nq), out((size_t) dk * nt * nq, 0.0f);
    std::vector<uint16_t> kb((size_t) dk * nhk * kv), vb((size_t) dk * nhk * kv), mb((size_t) kv * mrows);
    float                 scale = 0.125f;
    auto f16 = [](float x) {
        return (uint16_t) ggml_fp32_to_fp16(x);
    };
    uint32_t seed = 0x4641544eu;
    auto     rnd  = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return (float) ((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    for (size_t i = 0; i < q.size(); i++) {
        q[i] = rnd();
    }
    for (size_t i = 0; i < kb.size(); i++) {
        kb[i] = f16(rnd());
        vb[i] = f16(rnd());
    }
    // GAUDI_FA_SPARSE=S keeps one row in every S unmasked and masks the rest
    // with -inf — the shape test-backend-ops' `init_tensor_kq_mask_sparse`
    // creates (kv=4096 with n_kv_max=512 is one row in eight). 0 = dense.
    // With nt > 1 the last nt KV rows are the token batch, so a causal
    // frontier (token t sees up to kv - nt + t) is layered on top — the shape
    // llama's prefill mask has.
    const uint32_t sparse = gemv_env_u32("GAUDI_FA_SPARSE", 0);
    auto mask_val = [&](uint32_t r, uint32_t t) -> float {
        const bool future = nt > 1 && r > kv - nt + t;
        if ((sparse != 0 && (r % sparse) != 0) || future) {
            return -INFINITY;
        }
        return 0.1f * (float) (r % 5);
    };
    for (uint32_t t = 0; t < mrows; t++) {
        for (uint32_t r = 0; r < kv; r++) {
            mb[(size_t) t * kv + r] = f16(mask_val(r, mrows > 1 ? t : 0));
        }
    }

    if (!s.copy_h2d_direct(q_va, q.data(), q_bytes) || !s.copy_h2d_direct(k_va, kb.data(), kv_bytes) ||
        !s.copy_h2d_direct(v_va, vb.data(), kv_bytes) || !s.copy_h2d_direct(m_va, mb.data(), m_bytes) ||
        !s.copy_h2d_direct(sc_va, &scale, 4)) {
        printf("[FA KV FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[FA KV FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    // The descriptors mirror what gaudi-ops emits for the permuted cache view:
    // K/V are {DK, heads, n_kv} with the head stride spanning a whole head's
    // rows, i.e. the underlying plane is [head][row][DK] contiguous. **The
    // reference below indexes with this same head_stride**: the sim test's
    // tensors are head-*interleaved* (stride[1] = dk), and copying its index
    // expression here silently compares two different layouts (2026-10-31).
    const uint32_t head_stride = dk * kv;
    gaudi_launch_desc d = {};
    // h113: honour the dispatch's kernel-name seam, so this rung can price an
    // alternate FA ELF (the shipped body stays the default when unset). The
    // h109 record's shipped-vs-cephes rows were taken without this, so a
    // recipe that names GGML_GAUDI_FA_KERNEL on this rung used to be an A/A.
    const char * fa_name = getenv("GGML_GAUDI_FA_KERNEL");
    d.kernel_name    = fa_name != nullptr && fa_name[0] != '\0' ? fa_name : probe_body_default(PF_FA_KV);
    d.index_space[0] = nq * nt;   // flat (head, token) items, D8
    d.index_space[1] = nt;
    d.tensors[0]     = { q_va, { dk, nt, nq, 0, 0 }, 4, { 1, dk, (uint32_t) (dk * nt), 0, 0 } };
    d.tensors[1]     = { k_va, { dk, nhk, kv, 0, 0 }, 2, { 1, head_stride, dk, 0, 0 } };
    d.tensors[2]     = { v_va, { dk, nhk, kv, 0, 0 }, 2, { 1, head_stride, dk, 0, 0 } };
    d.tensors[3]     = { m_va, { kv, mrows, 0, 0, 0 }, 2, { 1, mrows > 1 ? kv : 0u, 0, 0, 0 } };
    d.tensors[4]     = { sc_va, { 1, 0, 0, 0, 0 }, 4, {} };
    d.tensors[5]     = { o_va, { dk, nt, nq, 0, 0 }, 4, { 1, dk, (uint32_t) (dk * nt), 0, 0 } };
    d.n_inputs       = 5;
    d.n_outputs      = 1;

    const auto   t0 = std::chrono::steady_clock::now();
    const int    rc = l->launch(d);
    const auto   t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (rc != 0) {
        printf("[FA KV FAIL] launch kv=%u nhk=%u gqa=%u nt=%u (%.3f ms)\n", kv, nhk, gqa, nt, ms);
        delete l;
        hlthunk_close(fd);
        return 1;
    }
    if (!s.copy_d2h_direct(out.data(), o_va, o_bytes)) {
        printf("[FA KV FAIL] readback\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }

    const double ns_per_row_head = ms * 1e6 / ((double) kv * nq * nt);
    // Gate on NMSE, the way the quantized kernels are gated (5e-4). A
    // per-element absolute tolerance cannot work on a long axis: the kernel
    // accumulates in f32 over n_kv rows while the reference is double, so the
    // miss grows with kv and lands on elements whose own value is near zero.
    // Measured at kv=4096 with the old per-element gate: worst miss 1.43x the
    // tolerance with abs 1.5e-6 on a reference of -9.6e-5, which is noise --
    // a layout bug misses by O(value) and takes whole heads with it.
    double   sq_err = 0.0, sq_ref = 0.0;
    double   max_abs = 0.0, max_ref = 0.0, max_out = 0.0;
    uint32_t max_h = 0, max_e = 0;
    if (verify) {
        for (uint32_t h = 0; h < nq; h++) {
            const uint32_t hk = h / gqa;
            for (uint32_t t = 0; t < nt; t++) {
                double M = -1e30, S = 0.0;
                std::vector<double> acc(dk, 0.0);
                const size_t        mrow = (size_t) (mrows > 1 ? t : 0) * kv;
                for (uint32_t r = 0; r < kv; r++) {
                    const double mv = ggml_fp16_to_fp32((ggml_fp16_t) mb[mrow + r]);
                    double       dot = 0.0;
                    for (uint32_t e = 0; e < dk; e++) {
                        const size_t ki = (size_t) e + (size_t) hk * head_stride + (size_t) r * dk;
                        dot += (double) q[e + (size_t) t * dk + (size_t) h * dk * nt] *
                               (double) ggml_fp16_to_fp32((ggml_fp16_t) kb[ki]);
                    }
                    const double sc = dot * (double) scale + mv;
                    const double Mn = std::max(M, std::max(sc, -1e30));
                    const double a  = std::exp(M - Mn);
                    const double p  = std::exp(sc - Mn);
                    for (uint32_t e = 0; e < dk; e++) {
                        const size_t vi = (size_t) e + (size_t) hk * head_stride + (size_t) r * dk;
                        acc[e] = acc[e] * a + p * (double) ggml_fp16_to_fp32((ggml_fp16_t) vb[vi]);
                    }
                    S = S * a + p;
                    M = Mn;
                }
                const double s_inv = S > 0.0 ? 1.0 / S : 0.0;
                for (uint32_t e = 0; e < dk; e++) {
                    const size_t oi  = (size_t) e + (size_t) t * dk + (size_t) h * dk * nt;
                    const double ref = acc[e] * s_inv;
                    const double got = out[oi];
                    const double ab  = std::fabs(got - ref);
                    sq_err += (got - ref) * (got - ref);
                    sq_ref += ref * ref;
                    if (ab > max_abs) {
                        max_abs = ab;
                        max_h   = h;
                        max_e   = e;
                        max_ref = ref;
                        max_out = got;
                    }
                }
            }
        }
    }
    const double nmse = sq_ref > 0.0 ? sq_err / sq_ref : 0.0;
    // 5e-4 is the gate the quantized GEMV kernels use on the same card.
    const bool ok = !verify || nmse < 5e-4;

    printf("[FA KV] kv=%u nhk=%u gqa=%u dk=%u nt=%u mrows=%u: %.3f ms (%.1f ns/row/head), verify %s, "
           "NMSE %.3e, max abs %.3e (h%u e%u: ref %.6g out %.6g)\n",
           kv, nhk, gqa, dk, nt, mrows, ms, ns_per_row_head, verify ? "on" : "off", nmse, max_abs, max_h, max_e,
           max_ref, max_out);
    delete l;
    hlthunk_close(fd);
    printf("[FA KV %s]\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ⓝ gdn_probe — GATED_DELTA_NET against a double-precision CPU recurrence.
//
// The op ships behind GGML_GAUDI_CLAIM_DELTA, was measured negative on perf
// (h21) and only found broken on text in h40. Neither oracle covers it:
// test-backend-ops' case graph carries L2_NORM (not implemented here, so the
// whole case is "not supported"), and the block's in-run check compares two
// device kernels, which says "they differ", never "which one is wrong".
//
// This rung owns its fixture, its descriptor and its reference. The descriptor
// is built exactly as gaudi-ops.cpp's GDN case builds it -- including the
// trailing-dim zeroing that `gaudi_tensor_view` applies, i.e. a one-token
// launch declares dims[2] == 0, not 1. That is the convention under test:
// `get_dim_size` reads the field literally (the FA dispatch has to restore
// extent-1 dims, flash_attn checks `> 0`), so a kernel that reads the token
// count from dim 2 must treat 0 as one.
//
// Output planes are seeded with a sentinel first: the rung's first question is
// "did the kernel write anything at all", which a value-only NMSE hides.
//
//   GAUDI_GDN_SV     head/state dim (64 or 128; default 128)
//   GAUDI_GDN_HV     v heads (default 32)
//   GAUDI_GDN_HQ     q heads (default = HV; may differ, h % 4 repeat contract)
//   GAUDI_GDN_HK     k heads (default = HQ)
//   GAUDI_GDN_NT     tokens per launch (default 1)
//   GAUDI_GDN_STEPS  consecutive launches, each state written by the previous
//                    launch is the next launch's s_in (default 1)
//
//                    h206: a multi-token recurrence must be ONE launch with
//                    NT=<tokens> STEPS=1. The gates g/beta are drawn per
//                    (head, token) but a launch indexes them by its LOCAL
//                    token index, so STEPS>1 with NT==1 replays the same gate
//                    every launch: the fp64 reference then compounds without
//                    bound (3.4e-7 -> 3.8e31 over 32 launches in h202) and
//                    fp32 saturates. That divergence is the harness horizon,
//                    not the body under test.
//   GAUDI_GDN_PAD    extra f32 elements per q/k/v row -- the padded row stride
//                    the conv output views carry in the model (default 0)
int rung_gdn() {
    const uint32_t sv    = gemv_env_u32("GAUDI_GDN_SV", 128);
    const uint32_t hv    = gemv_env_u32("GAUDI_GDN_HV", 32);
    const uint32_t hq    = gemv_env_u32("GAUDI_GDN_HQ", hv);
    const uint32_t hk    = gemv_env_u32("GAUDI_GDN_HK", hq);
    const uint32_t nt    = gemv_env_u32("GAUDI_GDN_NT", 1);
    const uint32_t steps = gemv_env_u32("GAUDI_GDN_STEPS", 1);
    const uint32_t pad   = gemv_env_u32("GAUDI_GDN_PAD", 0);
    // h202: the body under test and its GDN_ROW_BLOCKS. The shipped body is 2
    // blocks since h173; the h41-era fixture hard-coded hv*8, which was the
    // 8-block body's geometry and now over-runs the head dim.
    const char * const kn_env = getenv("GAUDI_GDN_KERNEL");
    const char * const kn     = (kn_env != nullptr && kn_env[0] != '\0') ? kn_env : probe_body_default(PF_GDN);
    const uint32_t row_blocks = gemv_env_u32("GAUDI_GDN_ROW_BLOCKS", 2);
    if ((sv != 64 && sv != 128) || hv == 0 || hq == 0 || hk == 0 || hv % hq != 0 || hv % hk != 0 ||
        nt == 0 || nt > 4096 || steps == 0 || steps > 64 || row_blocks == 0 || sv % row_blocks != 0) {
        printf("[GDN FAIL] bad shape sv=%u hv=%u hq=%u hk=%u nt=%u steps=%u blocks=%u\n", sv, hv, hq, hk,
               nt, steps, row_blocks);
        return 1;
    }
    // h206: the invalid recurrence form (see the comment block). Warn, do not
    // abort -- the single-launch cross-token carrier is still a valid test of
    // the state handoff, it just is not a 32-token recurrence.
    if (steps > 1 && nt == 1) {
        printf("[GDN WARN] steps>1 with nt==1 reuses the gates and diverges; use "
               "GAUDI_GDN_NT=<tokens> GAUDI_GDN_STEPS=1 for a recurrence\n");
    }

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[GDN FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);  // one launch at a time

    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[GDN FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    // row stride in elements; the model's q/k/v are views of the conv output
    // with a padded row stride, so the fixture can carry the same gap
    const uint32_t rstride = sv + pad;

    const uint64_t q_bytes = (uint64_t) rstride * hq * nt * 4;
    const uint64_t k_bytes = (uint64_t) rstride * hk * nt * 4;
    const uint64_t v_bytes = (uint64_t) rstride * hv * nt * 4;
    const uint64_t g_bytes = (uint64_t) hv * nt * 4;  // g and beta
    const uint64_t st_bytes = (uint64_t) sv * sv * hv * 4;
    const uint64_t o_bytes  = (uint64_t) sv * hv * nt * 4;  // attn
    uint64_t q_va = 0, k_va = 0, v_va = 0, g_va = 0, b_va = 0;
    uint64_t s_in_va = 0, s_out_va = 0, s_tmp_va = 0, a_va = 0;
    {
        const uint64_t sizes[9] = { q_bytes, k_bytes, v_bytes, g_bytes, g_bytes, st_bytes, st_bytes, st_bytes, o_bytes };
        uint64_t *     vas[9]   = { &q_va, &k_va, &v_va, &g_va, &b_va, &s_in_va, &s_out_va, &s_tmp_va, &a_va };
        for (int i = 0; i < 9; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[GDN FAIL] DRAM alloc %d (%llu B)\n", i, (unsigned long long) sizes[i]);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    // Fixture values in the range the upstream op test uses (g in [-20,-1e-4]
    // keeps the decay well-conditioned; beta in (0,1); v shifted positive).
    std::vector<float> q((size_t) rstride * hq * nt), k((size_t) rstride * hk * nt),
        v((size_t) rstride * hv * nt), g((size_t) hv * nt), b((size_t) hv * nt);
    std::vector<float> s0((size_t) sv * sv * hv);
    uint32_t           seed = 0x47444e31u;  // "GDN1"
    auto               rnd  = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return (float) ((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    auto rowpos = [rstride](uint32_t i, uint32_t h, uint32_t t, uint32_t heads) {
        return (size_t) i + (size_t) rstride * h + (size_t) rstride * heads * t;
    };
    for (uint32_t t = 0; t < nt; t++) {
        for (uint32_t h = 0; h < hq; h++) {
            for (uint32_t i = 0; i < sv; i++) {
                q[rowpos(i, h, t, hq)] = rnd();
            }
        }
        for (uint32_t h = 0; h < hk; h++) {
            for (uint32_t i = 0; i < sv; i++) {
                k[rowpos(i, h, t, hk)] = rnd();
            }
        }
        for (uint32_t h = 0; h < hv; h++) {
            for (uint32_t i = 0; i < sv; i++) {
                v[rowpos(i, h, t, hv)] = rnd() * 2.0f + 1.0f;
            }
            g[(size_t) h + (size_t) hv * t] = -20.0f + 19.9999f * (0.5f + 0.5f * rnd());
            b[(size_t) h + (size_t) hv * t] = 0.5f + 0.5f * rnd();
        }
    }
    for (size_t i = 0; i < s0.size(); i++) {
        s0[i] = rnd();
    }

    const float sentinel_attn  = -12345.0f;
    const float sentinel_state = -7777.0f;
    std::vector<float> attn((size_t) sv * hv * nt, sentinel_attn);
    std::vector<float> out((size_t) sv * sv * hv, sentinel_state);

    // the sentinel must be ON the device: seeding only the host vector made
    // the first sweep report uninitialised DRAM (1e38 / NaN) as if it were
    // kernel output, and the "unwritten" counters always read 0
    if (!s.copy_h2d_direct(q_va, q.data(), q_bytes) || !s.copy_h2d_direct(k_va, k.data(), k_bytes) ||
        !s.copy_h2d_direct(v_va, v.data(), v_bytes) || !s.copy_h2d_direct(g_va, g.data(), g_bytes) ||
        !s.copy_h2d_direct(b_va, b.data(), g_bytes) || !s.copy_h2d_direct(s_in_va, s0.data(), st_bytes) ||
        !s.copy_h2d_direct(a_va, attn.data(), o_bytes) ||
        !s.copy_h2d_direct(s_out_va, out.data(), st_bytes) ||
        !s.copy_h2d_direct(s_tmp_va, out.data(), st_bytes)) {
        printf("[GDN FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[GDN FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    // the dispatch's descriptor helper, verbatim: trailing extent-1 dims are 0
    auto strided = [](uint64_t va, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t s1, uint32_t s2) {
        ggml::gaudi::gaudi_tensor_view view = {};
        view.device_addr                   = va;
        view.element_size                  = 4;
        view.dims[0]                       = d0;
        view.dims[1]                       = d1;
        view.dims[2]                       = d2 > 1 ? d2 : 0;
        view.strides[0]                    = 1;
        view.strides[1]                    = s1;
        view.strides[2]                    = s2;
        return view;
    };
    auto state_view = [](uint64_t va, uint32_t sv, uint32_t hv) {
        ggml::gaudi::gaudi_tensor_view view = {};
        view.device_addr                   = va;
        view.element_size                  = 4;
        view.dims[0]                       = sv;
        view.dims[1]                       = sv;
        view.dims[2]                       = hv;
        return view;  // FCD strides: i + sv*j + sv*sv*h
    };

    // reference: M[h][j][i] = s[i + sv*j + sv*sv*h], double precision
    std::vector<double> M((size_t) sv * sv * hv);
    for (uint32_t h = 0; h < hv; h++) {
        for (uint32_t j = 0; j < sv; j++) {
            for (uint32_t i = 0; i < sv; i++) {
                M[((size_t) h * sv + j) * sv + i] = (double) s0[(size_t) i + (size_t) sv * j + (size_t) sv * sv * h];
            }
        }
    }
    std::vector<double> attn_ref((size_t) sv * hv * nt);

    // run one launch with s_in -> s_out, then read both outputs back
    auto one_step = [&](uint64_t in_va, uint64_t out_va, uint32_t t0) -> bool {
        ggml::gaudi::gaudi_launch_desc d = {};
        // h202: the body is selectable so the same fixture can A/B two ELFs.
        d.kernel_name    = kn;
        d.index_space[0] = hv * row_blocks;
        d.tensors[0]     = strided(q_va, sv, hq, nt, rstride, rstride * hq);
        d.tensors[1]     = strided(k_va, sv, hk, nt, rstride, rstride * hk);
        d.tensors[2]     = strided(v_va, sv, hv, nt, rstride, rstride * hv);
        d.tensors[3]     = strided(g_va, 1, hv, nt, 1, hv);
        d.tensors[4]     = strided(b_va, 1, hv, nt, 1, hv);
        d.tensors[5]     = state_view(in_va, sv, hv);
        // attn is FLAT: the kernel's scalar store honours only dim0 of its
        // address (measured -- a 3-D descriptor collapsed every (h,t) onto
        // h=0,t=0). Same memory element, flat index j + sv*h + sv*hv*t.
        d.tensors[6]     = { a_va, { sv * hv * nt, 0, 0, 0, 0 }, 4, {} };
        d.tensors[7]     = state_view(out_va, sv, hv);
        d.n_inputs       = 6;
        d.n_outputs      = 2;
        const int rc     = l->launch(d);
        if (rc != 0) {
            printf("[GDN FAIL] launch step (t0=%u) rc=%d\n", t0, rc);
            return false;
        }
        return true;
    };

    // the token chain: launch k consumes the state launch k-1 wrote. With
    // GAUDI_GDN_STEPS > 1 this is the cross-launch carrier, which the device
    // text path exercises once per decode token (state -> CPY -> next read).
    bool   ok_all = true;
    double nmse_attn_all = 0.0, nmse_state_all = 0.0;
    uint64_t unwritten_attn = 0, unwritten_state = 0;
    const auto t_start = std::chrono::steady_clock::now();
    for (uint32_t st = 0; st < steps; st++) {
        const uint64_t in_va  = (st == 0) ? s_in_va : (st % 2 == 1 ? s_out_va : s_tmp_va);
        const uint64_t out_va = (st == 0) ? s_out_va : (st % 2 == 1 ? s_tmp_va : s_out_va);
        if (!one_step(in_va, out_va, st * nt)) {
            ok_all = false;
            break;
        }
        if (!s.copy_d2h_direct(attn.data(), a_va, o_bytes) || !s.copy_d2h_direct(out.data(), out_va, st_bytes)) {
            printf("[GDN FAIL] readback step %u\n", st);
            ok_all = false;
            break;
        }

        for (uint32_t t = 0; t < nt; t++) {
            for (uint32_t h = 0; h < hv; h++) {
                const uint32_t qh = h % hq;
                const uint32_t kh = h % hk;
                const double   eg  = std::exp((double) g[(size_t) h + (size_t) hv * t]);
                const double   bet = (double) b[(size_t) h + (size_t) hv * t];
                double *       Mh  = &M[(size_t) h * sv * sv];
                for (uint32_t j = 0; j < sv; j++) {
                    for (uint32_t i = 0; i < sv; i++) {
                        Mh[(size_t) j * sv + i] *= eg;
                    }
                }
                double kq = 0.0;
                for (uint32_t i = 0; i < sv; i++) {
                    kq += (double) k[rowpos(i, kh, t, hk)] * (double) q[rowpos(i, qh, t, hq)];
                }
                for (uint32_t j = 0; j < sv; j++) {
                    double mka = 0.0, mqa = 0.0;
                    for (uint32_t i = 0; i < sv; i++) {
                        mka += Mh[(size_t) j * sv + i] * (double) k[rowpos(i, kh, t, hk)];
                        mqa += Mh[(size_t) j * sv + i] * (double) q[rowpos(i, qh, t, hq)];
                    }
                    const double vj = (double) v[rowpos(j, h, t, hv)];
                    const double dj = (vj - mka) * bet;
                    for (uint32_t i = 0; i < sv; i++) {
                        Mh[(size_t) j * sv + i] += dj * (double) k[rowpos(i, kh, t, hk)];
                    }
                    attn_ref[(size_t) j + (size_t) sv * h + (size_t) sv * hv * t] =
                        (mqa + dj * kq) / std::sqrt((double) sv);
                }
            }
        }

        double  sqe = 0.0, sqr = 0.0, maxa = 0.0, sqes = 0.0, sqrs = 0.0, maxs = 0.0;
        uint32_t bad_rows = 0;
        for (uint32_t t = 0; t < nt; t++) {
            for (uint32_t h = 0; h < hv; h++) {
                for (uint32_t j = 0; j < sv; j++) {
                    const size_t oi = (size_t) j + (size_t) sv * h + (size_t) sv * hv * t;
                    const double ref = attn_ref[oi];
                    const double got = (double) attn[oi];
                    sqe += (got - ref) * (got - ref);
                    sqr += ref * ref;
                    maxa = std::max(maxa, std::fabs(got - ref));
                    bool row_bad = false;
                    for (uint32_t i = 0; i < sv; i++) {
                        const double rs = M[((size_t) h * sv + j) * sv + i];
                        const double gs = (double) out[(size_t) i + (size_t) sv * j + (size_t) sv * sv * h];
                        sqes += (gs - rs) * (gs - rs);
                        sqrs += rs * rs;
                        maxs = std::max(maxs, std::fabs(gs - rs));
                        if (std::fabs(gs - rs) > 1e-3) {
                            row_bad = true;
                        }
                    }
                    bad_rows += row_bad ? 1 : 0;
                }
            }
        }
        unwritten_attn  = 0;
        unwritten_state = 0;
        for (size_t i = 0; i < attn.size(); i++) {
            unwritten_attn += attn[i] == sentinel_attn ? 1 : 0;
        }
        for (size_t i = 0; i < out.size(); i++) {
            unwritten_state += out[i] == sentinel_state ? 1 : 0;
        }
        const double na = sqr > 0.0 ? sqe / sqr : 0.0;
        const double ns = sqrs > 0.0 ? sqes / sqrs : 0.0;
        nmse_attn_all  = na;
        nmse_state_all = ns;
        printf("[GDN] sv=%u hv=%u hq=%u hk=%u nt=%u pad=%u step %u/%u: attn NMSE %.3e max %.3e, "
               "state NMSE %.3e max %.3e, bad rows %u/%u, unwritten attn %llu/%llu state %llu/%llu\n",
               sv, hv, hq, hk, nt, pad, st + 1, steps, na, maxa, ns, maxs, bad_rows, sv * hv * nt,
               (unsigned long long) unwritten_attn, (unsigned long long) attn.size(),
               (unsigned long long) unwritten_state, (unsigned long long) out.size());
        // which rows of attn[h=0, t=0] actually received a value: a partial
        // store shows up as a sparse mask, not as a count
        uint64_t m0 = 0, m1 = 0;
        for (uint32_t j = 0; j < sv; j++) {
            if (attn[j] == sentinel_attn) {
                continue;
            }
            if (j < 64) {
                m0 |= 1ull << j;
            } else {
                m1 |= 1ull << (j - 64);
            }
        }
        printf("[GDN] attn write mask h0t0: 0x%016llx 0x%016llx\n", (unsigned long long) m0,
               (unsigned long long) m1);
        if (!(na < 5e-4 && ns < 5e-4)) {
            ok_all = false;
        }
    }
    const auto   t_end = std::chrono::steady_clock::now();
    const double ms    = std::chrono::duration<double, std::milli>(t_end - t_start).count() / (double) steps;
    printf("[GDN] %.3f ms/launch (one CS per launch, nt=%u)\n", ms, nt);
    // h202: dump the final state and attn so two bodies can be compared
    // element-wise on the host (the dense-vs-LUT numeric gate).
    const char * const dump = getenv("GAUDI_GDN_DUMP");
    if (ok_all && dump != nullptr && dump[0] != '\0') {
        FILE * f = fopen(dump, "wb");
        if (f == nullptr) {
            printf("[GDN FAIL] cannot open dump %s\n", dump);
            ok_all = false;
        } else {
            const uint32_t hdr[3] = { sv, hv, nt };
            const size_t   nw  = fwrite(hdr, sizeof(hdr), 1, f);
            const size_t   ns  = fwrite(out.data(), sizeof(float), out.size(), f);
            const size_t   na  = fwrite(attn.data(), sizeof(float), attn.size(), f);
            fclose(f);
            if (nw != 1 || ns != out.size() || na != attn.size()) {
                printf("[GDN FAIL] short dump %s\n", dump);
                ok_all = false;
            } else {
                printf("[GDN] dump %s: sv=%u hv=%u nt=%u state=%zu attn=%zu floats (kernel %s)\n", dump, sv,
                       hv, nt, out.size(), attn.size(), kn);
            }
        }
    }
    (void) nmse_attn_all;
    (void) nmse_state_all;

    delete l;
    hlthunk_close(fd);
    printf("[GDN %s]\n", ok_all ? "PASS" : "FAIL");
    return ok_all ? 0 : 1;
}

int rung_q8_perf() {
    const uint32_t k    = gemv_env_u32("GAUDI_Q8_K", 14336);
    const uint32_t n    = gemv_env_u32("GAUDI_Q8_N", 4096);
    const uint32_t runs = gemv_env_u32("GAUDI_Q8_RUNS", 30);
    // GAUDI_Q8_TOK: the column count (M9 / h118). The deployed prefill route
    // sends index_space[1] = n_tok, and the launcher partitions only dim0, so
    // one work item iterates every column. At TOK=1 this rung is the decode
    // arm it always was; at TOK>=2 it reproduces the prefill body's column
    // re-read, which is the only shape M9 can be priced on. The activation and
    // partial planes are n_tok-major, exactly as the dispatch builds them.
    const uint32_t tok  = gemv_env_u32("GAUDI_Q8_TOK", 1);
    if (k == 0 || n == 0 || k % 32 != 0 || n % 256 != 0 || runs == 0 || tok == 0) {
        printf("[Q8 FAIL] bad shape (K %u must be %%32, N %u must be %%256, TOK %u)\n", k, n, tok);
        return 1;
    }
    const uint32_t nb = k / 32;

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[Q8 FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    // rung: one launch per measurement, so no batch passes (h4-notes §23)
    setenv("GGML_GAUDI_BATCH", "0", 1);
    hlthunk_session & s = gaudi_session_for_fd(fd);

    const uint64_t xq_bytes = (uint64_t) k * tok, xd_bytes = (uint64_t) nb * 4 * tok;
    const uint64_t wq_bytes = (uint64_t) n * k, wd_bytes = (uint64_t) n * nb * 2;
    // GAUDI_Q8_W_SRAM=1: both weight planes live in SRAM (the P3 gate on the
    // deployed q8 body). +0x200000 avoids the launcher's CB ring at +0x1000.
    const bool     w_sram    = gemv_env_u32("GAUDI_Q8_W_SRAM", 0) != 0;
    const uint64_t sram_base = s.hw_ip().sram_base_address;
    uint64_t       wq_dst    = 0, wd_dst = 0;
    if (w_sram) {
        const uint64_t off = 0x200000;
        if (sram_base == 0 || s.hw_ip().sram_size < off + wq_bytes + wd_bytes + 64) {
            printf("[Q8 FAIL] GAUDI_Q8_W_SRAM: weights %llu+%llu B do not fit SRAM (%llu B)\n",
                   (unsigned long long) wq_bytes, (unsigned long long) wd_bytes,
                   (unsigned long long) s.hw_ip().sram_size);
            hlthunk_close(fd);
            return 1;
        }
        wq_dst = sram_base + off;
        wd_dst = sram_base + off + ((wq_bytes + 63) & ~(uint64_t) 63);
    }
    // K22: split-K writes SPLITK partials per row, so the output plane is n*S
    const uint32_t splitk = gemv_env_u32("GAUDI_Q8_SPLITK", 0);
    const uint64_t o_bytes  = (uint64_t) n * 4 * (splitk != 0 ? splitk : 1) * tok;
    uint64_t       xq_va = 0, xd_va = 0, wq_va = 0, wd_va = 0, o_va = 0;
    {
        const uint64_t sizes[5] = { xq_bytes, xd_bytes, wq_bytes, wd_bytes, o_bytes };
        uint64_t *     vas[5]   = { &xq_va, &xd_va, &wq_va, &wd_va, &o_va };
        for (int i = 0; i < 5; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[Q8 FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    std::vector<int8_t>   xq((size_t) k * tok);
    std::vector<float>    xd((size_t) nb * tok);
    std::vector<int8_t>   wq((size_t) n * k);
    std::vector<uint16_t> wd((size_t) n * nb);
    std::vector<float>    out((size_t) n * (splitk != 0 ? splitk : 1) * tok, -1.0f);

    // Realistic magnitudes on purpose: the first version of this fixture used
    // x_q == 1 and w_d == 1, which keeps every lane's product small enough for
    // the int16 MAC accumulator to survive a whole 32-element chain. With real
    // data 32 chained products wrap, and the wrapped sum still looks plausible
    // — that is exactly how the overflow hid (h4-oracle-notes §11.1).
    // Each column carries the same activation, so any column-dependent
    // behaviour (a column that never ran, a lane crossing into its neighbour)
    // shows up as a column that differs from column 0.
    for (uint32_t c = 0; c < tok; c++) {
        for (uint32_t kk = 0; kk < k; kk++) {
            xq[(size_t) c * k + kk] = (int8_t) (((kk * 7 + 11) % 61) - 30);
        }
        for (uint32_t b = 0; b < nb; b++) {
            xd[(size_t) c * nb + b] = 0.5f + (float) (b % 5) * 0.25f;
        }
    }

    // row-interleaved: w_q position r carries row (r>>2)+64*(r&3) within each
    // 256-row block -- the inverse of the shipped x2 MAC map (lane L reads
    // position 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)), the same formula the host
    // repack uses (gaudi-q8-repack.cpp) and the Q8 A/B rung uses below. h98
    // repaired this from the old single-operand mac.i8 inverse
    // ((r>>1)+128*(r&1)), which no longer matched the body. Weights are
    // full 8-bit: the kernel chains four products against the 7-bit (63)
    // activation, which is the int16-safe point (4 * 127 * 63 = 32004).
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t blk   = r / 256, loc = r % 256;
        const uint32_t row   = blk * 256 + (loc >> 2) + 64 * (loc & 3);
        for (uint32_t kk = 0; kk < k; kk++) {
            // the kernel reads the weight plane as flat bytes: k*N + row
            wq[(size_t) kk * n + r] = (int8_t) ((row * 3 + kk * 5) & 0x7f);
        }
        for (uint32_t b = 0; b < nb; b++) {
            // w_d is NOT interleaved: natural row order, block-major
            wd[(size_t) b * n + row] = ggml_fp32_to_fp16(0.25f + (float) ((row * 13 + b * 7) % 9) * 0.125f);
        }
    }
    if (!(s.copy_h2d_direct(xq_va, xq.data(), xq_bytes) &&
          s.copy_h2d_direct(xd_va, xd.data(), xd_bytes) &&
          s.copy_h2d_direct(w_sram ? wq_dst : wq_va, wq.data(), wq_bytes) &&
          s.copy_h2d_direct(w_sram ? wd_dst : wd_va, wd.data(), wd_bytes) &&
          s.copy_h2d_direct(o_va, out.data(), o_bytes))) {
        printf("[Q8 FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }
    printf("[Q8] K=%u N=%u TOK=%u splitk=%u | weights %s (0x%llx/0x%llx)\n", k, n, tok, splitk,
           w_sram ? "in SRAM" : "in DRAM", (unsigned long long) (w_sram ? wq_dst : wq_va),
           (unsigned long long) (w_sram ? wd_dst : wd_va));

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[Q8 FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }
    gaudi_launch_desc d = {};
    // GAUDI_Q8_KERNEL selects a variant for the K14 falsifier
    // (gemv_q8_0_k14_{xhoist,split,both}); GAUDI_Q8_SPLITK=S selects the K22
    // split-K kernel with S slices (gemv_q8_0_splitk<S>). Default: shipped.
    const char * q8k = getenv("GAUDI_Q8_KERNEL");
    static char  splitk_name[40];
    if (q8k == nullptr || q8k[0] == '\0') {
        if (splitk != 0) {
            snprintf(splitk_name, sizeof(splitk_name), "ggml_gemv_q8_0_splitk%u", splitk);
            q8k = splitk_name;
        } else {
            q8k = "ggml_gemv_q8_0_lanes";
        }
    }
    d.kernel_name       = q8k;
    // split-K multiplies the item count: (N/256) row blocks x S slices
    d.index_space[0]    = ((n + 255) / 256) * (splitk != 0 ? splitk : 1);
    // K16 gave the kernel a column axis (index-space dim1). A 1-D index space
    // (dim1 == 0) makes the column loop run zero times, so the kernel stores
    // nothing — the pre-K16 rung silently became a no-op. Keep one column
    // unless GAUDI_Q8_TOK asks for the prefill column count.
    d.index_space[1]    = tok;
    d.tensors[0]        = { xq_va, { k, tok, 0, 0, 0 }, 1, {} };
    d.tensors[1]        = { xd_va, { nb, tok, 0, 0, 0 }, 4, {} };
    d.tensors[2]        = { w_sram ? wq_dst : wq_va, { n * k, 0, 0, 0, 0 }, 1, {} };  // flat bytes
    d.tensors[3]        = { w_sram ? wd_dst : wd_va, { n, nb, 0, 0, 0 }, 2, {} };
    d.tensors[4]        = { o_va, { n, splitk != 0 ? splitk : 1, tok, 0, 0 }, 4, {} };
    d.n_inputs          = 4;
    d.n_outputs         = 1;

    if (l->launch(d) != 0 || !s.copy_d2h_direct(out.data(), o_va, o_bytes)) {
        printf("[Q8 FAIL] launch/readback\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }
    {  // spot-check from the fixture's own definition, first rows (full-N would
       // cost N*K host flops — the int16-overflow class shows up in row 0).
       // GAUDI_Q8_NOSCHECK=1 skips it for the K14 falsifier's xhoist variant,
       // which reuses one activation broadcast for 32 k on purpose (perf-only).
        uint32_t bad = 0;
        // split-K writes SPLITK partials: sum them here (the reduce kernel is a
        // separate launch), so the device kernel is still checked against the
        // same reference -- the mock passing while every card shape failed is
        // exactly the gap this closes.
        const bool noscheck = gemv_env_u32("GAUDI_Q8_NOSCHECK", 0) != 0;
        const uint32_t rows_checked = n < 8 ? n : 8;
        if (splitk != 0 && gemv_env_u32("GAUDI_Q8_DEBUG", 0) != 0) {
            // per-slice dump: separates "a slice never ran" from "a slice is wrong"
            printf("[Q8] row 0 partials:");
            for (uint32_t sl = 0; sl < splitk; sl++) {
                printf(" s%u=%.4f", sl, out[(size_t) sl * n]);
            }
            printf("\n");
        }
        for (uint32_t row = 0; !noscheck && row < rows_checked; row++) {
            double want = 0;
            for (uint32_t kk = 0; kk < k; kk++) {
                const uint32_t blk = kk / 32;
                want += (double) xq[kk] * xd[blk] * ((row * 3 + kk * 5) & 0x7f) *
                        ggml_fp16_to_fp32(wd[(size_t) blk * n + row]);
            }
            float got_row = out[row];
            if (splitk != 0) {
                got_row = 0.0f;
                for (uint32_t sl = 0; sl < splitk; sl++) {
                    got_row += out[(size_t) sl * n + row];
                }
            }
            if (fabs(got_row - want) > 1e-3 * fabs(want) + 1e-2) {
                if (bad == 0) {
                    printf("[Q8] row %u: got %g want %g\n", row, out[row], want);
                }
                bad++;
            }
            if (bad != 0) {
                // full low-row table for lane-order forensics
                printf("[Q8] dev/want row %u: %.6f / %.6f\n", row, out[row], want);
            }
        }
        printf("[Q8 PERF %s] spot-check (%s)\n", bad == 0 ? "PASS" : "FAIL",
               noscheck ? "skipped by GAUDI_Q8_NOSCHECK" : "first rows checked");
        if (bad != 0) {
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        // M9 (h118): every column carries the same activation and the same
        // weights, so every column's result must equal column 0's. A column
        // that never ran, or a tile that read its neighbour's column, shows
        // up here and nowhere else -- the row check above only looks at
        // column 0.
        if (!noscheck && tok > 1) {
            const size_t col_stride = (size_t) n * (splitk != 0 ? splitk : 1);
            uint32_t     col_bad    = 0;
            for (uint32_t c = 1; c < tok; c++) {
                for (uint32_t row = 0; row < rows_checked; row++) {
                    const float a = out[row];
                    const float b = out[col_stride * c + row];
                    if (fabsf(a - b) > 1e-3f * fabsf(a) + 1e-2f) {
                        if (col_bad == 0) {
                            printf("[Q8] column %u row %u: %g vs column0 %g\n", c, row, b, a);
                        }
                        col_bad++;
                    }
                }
            }
            printf("[Q8 PERF %s] column check: %u x %u outputs vs column 0\n",
                   col_bad == 0 ? "PASS" : "FAIL", tok, rows_checked);
            if (col_bad != 0) {
                delete l;
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    std::vector<double> us;
    for (uint32_t i = 0; i <= runs; i++) {
        const auto     t0  = std::chrono::steady_clock::now();
        const int      rc  = l->launch(d);
        const auto     t1  = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[Q8 FAIL] timed launch %u\n", i);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        if (i > 0) {
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    delete l;
    std::sort(us.begin(), us.end());
    const double   med   = us[us.size() / 2];
    const uint64_t wbytes = wq_bytes + wd_bytes;
    // M9 (h118): the weight plane is ISSUED once per column tile, not once per
    // launch. GAUDI_Q8_TILE names the body's tile width (2 = the shipped
    // splitk4_tok2 body, 4 = the tok4 bodies); at TOK=1 the factor is 1 and
    // this is the P3/decode arm. The issued rate is the number that says
    // whether the body is bandwidth-bound at all.
    const uint32_t tile   = gemv_env_u32("GAUDI_Q8_TILE", 2) == 0 ? 2u
                                                                  : gemv_env_u32("GAUDI_Q8_TILE", 2);
    const double   factor = tok > 1 ? (double) ((tok + tile - 1) / tile) : 1.0;
    const double   issued = (double) wbytes * factor;
    printf("[Q8 PERF] median %.1f us/run | K=%u N=%u TOK=%u tile=%u | plane %.1f MB -> %.1f GB/s"
           " | issued %.1f MB (x%.0f) -> %.1f GB/s | %.1f GFLOPS\n",
           med, k, n, tok, tile, (double) wbytes / 1e6, (double) wbytes / med / 1e3, issued / 1e6,
           factor, issued / med / 1e3, 2.0 * (double) k * n * tok / med / 1e3);
    hlthunk_close(fd);
    return 0;
}

int rung_gemv_perf() {
    const uint32_t k      = gemv_env_u32("GAUDI_GEMV_K", 14336);
    const uint32_t n      = gemv_env_u32("GAUDI_GEMV_N", 4096);
    const uint32_t runs   = gemv_env_u32("GAUDI_GEMV_RUNS", 30);
    const uint32_t warm   = gemv_env_u32("GAUDI_GEMV_WARMUP", 5);
    const char *   kernel = getenv("GAUDI_GEMV_KERNEL");
    if (kernel == nullptr || kernel[0] == '\0') {
        kernel = "gemv_f32";
        // sweep convenience: pick the block variant from GGML_GAUDI_TPC_ROWS
        const uint32_t rr = gemv_env_u32("GGML_GAUDI_TPC_ROWS", 1);
        if (rr == 2 || rr == 4 || rr == 8 || rr == 16) {
            static char rk[24];
            snprintf(rk, sizeof(rk), "gemv_f32_r%u", rr);
            kernel = rk;
        }
    }
    const probe_body_row * body = probe_body_by_alias(PF_GEMV, kernel);
    if (body == nullptr) {
        printf("[GEMV PERF FAIL] unknown GAUDI_GEMV_KERNEL '%s'\n", kernel);
        return 1;
    }
    const bool stream = (body->flags & PB_STREAM) != 0;
    const bool lanes  = (body->flags & PB_LANES) != 0;  // K5: output in lanes
    // K3/K15: 16-bit weights AND a 16-bit activation, so the dot runs on
    // v_bf16_mac_acc32_b / v_f16_mac_acc32_b (128 MACs, f32 accumulate) with
    // no upconvert. Per 128 k that is 2 loads + 1 MAC against the upconvert
    // kernels' 3 loads + 1 convert + 2 f32 MACs. halfw is the current
    // upconvert kernel (f32 activation, 16-bit weights) -- the A/B baseline in
    // the same rung and at the same shape.
    const bool wide  = (body->flags & PB_WIDE) != 0;
    const bool halfw = (body->flags & PB_HALFW) != 0;
    const bool f16k  = (body->flags & PB_F16) != 0;
    uint32_t   rows   = body->rows != 0 ? body->rows : 1;
    if (k == 0 || n == 0 || k % 64 != 0 || k > (1u << 22) || n > (1u << 22) || runs == 0) {
        printf("[GEMV PERF FAIL] bad GAUDI_GEMV_K %u / GAUDI_GEMV_N %u / RUNS %u"
               " (K must be a multiple of 64)\n", k, n, runs);
        return 1;
    }
    if (lanes && n % 64 != 0) {
        printf("[GEMV PERF FAIL] gemv_lanes needs N %% 64 == 0 (full 64-lane store), N=%u\n", n);
        return 1;
    }
    const uint64_t o_elems = stream ? (uint64_t) n * 64 : n;
    const uint32_t xesz    = wide ? 2u : 4u;            // activation element size
    const uint32_t wesz    = (wide || halfw) ? 2u : 4u; // weight element size

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[GEMV PERF FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // H4 rungs measure the direct-CS path
    // batch mode is the backend default since S11 (launches queue into passes
    // and submit at a graph boundary); a rung measures ONE launch, so it must
    // stay on the per-op path. This is why the rung's spot-check has been
    // failing since S11 landed (h4-oracle-notes §22.6).
    setenv("GGML_GAUDI_BATCH", "0", 1);

    // the launcher shares this per-fd session (one hlthunk_open per device)
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[GEMV PERF FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    uint64_t x_va = 0, w_va = 0, o_va = 0;
    {
        const uint64_t sizes[3] = { (uint64_t) k * xesz, (uint64_t) k * n * wesz, o_elems * 4 };
        uint64_t *    vas[3]    = { &x_va, &w_va, &o_va };
        for (int i = 0; i < 3; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i] = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {  // alloc failure with free memory = aborted CS
                printf("[GEMV PERF FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }  // handles leak with the process (bring-up rung)
    }

    // GAUDI_GEMV_ACT_SRAM=1: stage the activation in SRAM and point its
    // descriptor there. Tests protential-optimization K6 — every output row
    // re-reads the whole K-vector, so at N rows the activation traffic is
    // N*K*4 B = the weight traffic exactly. If those re-reads miss the TPC
    // cache, half the DRAM bandwidth goes to x and this removes it (one 57 KB
    // staging copy per launch buys 235 MB of reads back). No kernel change:
    // the descriptor base is just a different device VA.
    const bool act_sram = gemv_env_u32("GAUDI_GEMV_ACT_SRAM", 0) != 0;
    // GAUDI_GEMV_W_SRAM=1: stage the WEIGHT plane in SRAM and point its
    // descriptor there. This is M2's P3 gate: the deployed GEMV is
    // latency-starved per TPC (45-55 GB/s against a 97 GB/s load pipe), so
    // the same body reading the same bytes from SRAM should move if DRAM
    // latency is the binding term. It is also the test of whether the tensor
    // unit accepts an SRAM base at all. The whole plane must fit (f32:
    // k*N*4 <= ~47 MiB, e.g. K=14336/N=512 = 29.4 MiB).
    const bool     w_sram    = gemv_env_u32("GAUDI_GEMV_W_SRAM", 0) != 0;
    const uint64_t sram_base = s.hw_ip().sram_base_address;
    const uint64_t sram_size = s.hw_ip().sram_size;
    const uint64_t w_bytes_need = (uint64_t) k * n * wesz;
    uint64_t       w_dst_va     = w_va;
    uint64_t       act_va       = act_sram ? sram_base + 0x200000 : x_va;
    if (w_sram) {
        // +0x200000, same as ACT_SRAM: the launcher owns sram_base+0x1000
        // upward for its per-launch TPC CB ring (64 slots), so anything below
        // ~1 MiB is overwritten by the first launch (measured: weights at
        // +0x1000 turn the output into -1e38 garbage, not a fault).
        const uint64_t w_off = 0x200000;
        if (sram_base == 0 || sram_size < w_off + w_bytes_need) {
            printf("[GEMV PERF FAIL] GAUDI_GEMV_W_SRAM: weight %llu B does not fit "
                   "SRAM (%llu B)\n", (unsigned long long) w_bytes_need,
                   (unsigned long long) sram_size);
            hlthunk_close(fd);
            return 1;
        }
        w_dst_va = sram_base + w_off;
        if (act_sram) {  // keep the activation above the weights
            act_va = sram_base + ((w_off + w_bytes_need + 63) & ~(uint64_t) 63);
        }
    }
    if (act_sram && (sram_base == 0 || sram_size < (act_va - sram_base) + (uint64_t) k * xesz)) {
        printf("[GEMV PERF FAIL] GAUDI_GEMV_ACT_SRAM: SRAM too small (%llu B)\n",
               (unsigned long long) sram_size);
        hlthunk_close(fd);
        return 1;
    }

    // deterministic data (gemv_probe's): x = 1, w[k,row] = row, {K,N} FCD-first
    std::vector<float> x(k, 1.0f), w((size_t) k * n), o((size_t) o_elems, -12345.0f);
    for (size_t i = 0; i < w.size(); i++) {
        w[i] = (float) (i / k);  // element (k,row) sits at row*K + k
    }
    // 16-bit staging for the wide probes. The fixture stays integer and the
    // reference below rounds through the same function, so the check is exact:
    // the kernel sums k copies of q16(row).
    std::vector<uint16_t> x16, w16;
    auto                  q16 = [&](float v) -> uint16_t {
        return f16k ? (uint16_t) ggml_fp32_to_fp16(v) : ggml_fp32_to_bf16(v).bits;
    };
    if (wide || halfw) {
        if (wide) {
            x16.assign(k, q16(1.0f));
        }
        w16.resize((size_t) k * n);
        for (size_t i = 0; i < w16.size(); i++) {
            w16[i] = q16((float) (i / k));
        }
    }
    if (lanes) {
        // K5: the tensor unit will not walk dim0 by a non-unit stride (h4-notes
        // §6), so stage the weights N-fastest instead: element (k,row) moves to
        // k*N + row, and the descriptor's dim0 (rows) becomes contiguous. The
        // transpose is host-side setup and outside the timed region — this
        // answers the PERF question ("is lanes=rows faster?"); a real deployment
        // would need a repack (catalogue K7).
        std::vector<float> wt((size_t) k * n);
        for (uint32_t row = 0; row < n; row++) {
            for (uint32_t kk = 0; kk < k; kk++) {
                wt[(size_t) kk * n + row] = w[(size_t) row * k + kk];
            }
        }
        w.swap(wt);
    }
    const void * xp     = wide ? (const void *) x16.data() : (const void *) x.data();
    const size_t xbytes = wide ? x16.size() * 2 : x.size() * sizeof(float);
    const void * wp     = (wide || halfw) ? (const void *) w16.data() : (const void *) w.data();
    const size_t wbytes = (wide || halfw) ? w16.size() * 2 : w.size() * sizeof(float);
    // sram_write emits ONE LIN_DMA packet; a weight-sized staging (tens of MB)
    // needs the chunked copy path (the direct path chunks at ~32-64 KiB).
    const bool x_ok = sram_write(fd, s, act_va, xp, xbytes, "x");
    const bool w_ok = w_sram ? s.copy_h2d_direct_chunked(w_dst_va, wp, wbytes)
                             : sram_write(fd, s, w_dst_va, wp, wbytes, "w");
    const bool o_ok = sram_write(fd, s, o_va, o.data(), o.size() * sizeof(float), "o");
    if (!(x_ok && w_ok && o_ok)) {
        printf("[GEMV PERF FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }
    printf("[GEMV PERF] activation %s (0x%llx), weights %s (0x%llx)\n",
           act_sram ? "in SRAM" : "in DRAM", (unsigned long long) act_va,
           w_sram ? "in SRAM" : "in DRAM", (unsigned long long) w_dst_va);

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[GEMV PERF FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }
    const std::string kname = std::string("ggml_") + kernel;
    gaudi_launch_desc   d   = {};
    d.kernel_name    = kname.c_str();
    d.index_space[0] = lanes ? (n + 63) / 64 : (n + rows - 1) / rows;
    // dim1 = columns. The kernels loop `for (c = start[1]; c < end[1]; ++c)`,
    // so an unset dim1 (the launcher maps index_space[i] straight to tid[i])
    // makes that loop empty and the CS retire having computed nothing. The
    // backend always sends n_tok here; a single-launch rung must too.
    d.index_space[1] = 1;
    d.tensors[0]     = { act_va, { k, 0, 0, 0, 0 }, xesz, {} };
    d.tensors[1]     = { w_dst_va, { k, n, 0, 0, 0 }, wesz, {} };  // stays 2-D: block kernels read N
    if (lanes) {
        // K5: weights staged N-fastest ({N,K}, dim0 contiguous), so a 64-lane
        // load walks rows and lane j = row row0+j at a fixed k
        d.tensors[1].dims[0]    = n;
        d.tensors[1].dims[1]    = k;
        d.tensors[1].strides[0] = 1;
        d.tensors[1].strides[1] = n;
    }
    d.tensors[2]     = { o_va, { (uint32_t) o_elems, 0, 0, 0, 0 }, 4, {} };
    d.n_inputs       = 2;
    d.n_outputs      = 1;

    printf("[GEMV PERF] kernel=%s K=%u N=%u rows=%u runs=%u warmup=%u parts=%u%s"
           " (GGML_GAUDI_TPC_PARTS or dcore0 default)\n",
           kernel, k, n, rows, runs, warm, gemv_env_u32("GGML_GAUDI_TPC_PARTS", 6),
           lanes ? " [lanes=rows]" : "");

    for (uint32_t i = 0; i < warm; i++) {
        if (l->launch(d) != 0) {
            printf("[GEMV PERF FAIL] warmup launch %u\n", i);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
    }

    {  // correctness spot-check: a broken kernel must not post a perf number
        std::vector<float> got((size_t) o_elems, 0.0f);
        if (!sram_read(fd, s, o_va, got.data(), got.size() * sizeof(float))) {
            printf("[GEMV PERF FAIL] spot-check readback\n");
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        const float    mul        = stream ? (float) (k / 64) : (float) k;  // per-lane ref
        const uint32_t lane_group = stream ? 64 : 1;
        // wide probes stage q16(row) as the weight, so the reference rounds
        // through the same conversion (raw integer would differ by up to half
        // a bf16 ulp, past the relative tolerance below)
        auto ref_of = [&](size_t i) -> float {
            const float r = (float) (i / lane_group);
            if (!(wide || halfw)) {
                return mul * r;
            }
            const uint16_t q = q16(r);
            return mul * (f16k ? ggml_fp16_to_fp32((ggml_fp16_t) q)
                               : ggml_bf16_to_fp32(ggml_bf16_t{ q }));
        };
        uint32_t       bad        = 0;
        for (size_t i = 0; i < got.size(); i++) {
            const float ref = ref_of(i);
            // relative tolerance: the accumulators are f32 and the reference
            // products reach K*row (5.9e7 at K=14336, row=4095 — past 2^24), so
            // exact equality would reject a correct kernel on rounding alone
            const float tol = 1e-3f * fabsf(ref) + 1e-2f;
            bad += fabsf(got[i] - ref) > tol;
        }
        printf("[GEMV PERF %s] spot-check: %zu outputs vs CPU reference\n",
               bad == 0 ? "PASS" : "FAIL", got.size());
        if (bad != 0) {
            size_t shown = 0;
            for (size_t i = 0; i < got.size() && shown < 6; i++) {
                const float ref = ref_of(i);
                const float tol = 1e-3f * fabsf(ref) + 1e-2f;
                if (fabsf(got[i] - ref) > tol) {
                    printf("  [%zu] got=%g want %g\n", i, got[i], ref);
                    shown++;
                }
            }
        }
        if (bad != 0) {
            delete l;
            hlthunk_close(fd);
            return 1;
        }
    }

    // launch-timing report (GGML_GAUDI_LAUNCH_TIMING): the tensor setup above
    // runs through the same session (235 MB of staging copies), so drop those
    // counts — the averages must describe one launch, not setup + launches.
    timing::get().reset();

    std::vector<double> us(runs);
    for (uint32_t i = 0; i < runs; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = l->launch(d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[GEMV PERF FAIL] timed launch %u\n", i);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    const double med    = us[us.size() / 2];
    const double bytes  = (double) k * n * wesz;
    const double gbps   = bytes / (med * 1e-6) / 1e9;
    const double gflops = 2.0 * k * n / med / 1e3;
    printf("[GEMV PERF] median %.1f us/run (min %.1f max %.1f) | weights %.2f MB -> %.1f GB/s"
           " (%.1f%% of 2.45 TB/s) | %.2f GFLOPS\n",
           med, us.front(), us.back(), bytes / 1e6, gbps, gbps / 24.5, gflops);
    l->debug_dump();
    delete l;
    hlthunk_close(fd);
    printf("[GEMV PERF PASS]\n");
    return 0;
}

// ⓝ gemv_bias_perf — h486: the bias-epilogue price, model-free.
//
// The h435 tg16 census found 48 `MUL_MAT(m=48,k=5120) -> ADD(48x1x1)` pairs
// per graph. h481 registered `gemv_q4_0_bias` (glue id 69, own ELF): the Q4_0
// GEMV with the bias added after the block loop. The pre-registered decision
// is narrow: does the fused launch separate from the shipped two-launch
// `GEMV + add_f32` chain by >= 15 % in us per PAIR at the production shape?
// Under 15 % the lane closes (the standing ADD launch is cheaper than the
// census priced it).
//
// Both arms read the SAME staged planes (the sim test's repacked Q4_0
// fixture: x_q/x_d int8+f32 activation, w_q/w_d nibble+fp16 weight, 192 B
// f32 bias), the same descriptor geometry the dispatch builds at this shape
// (index space {n_pad/256, 1}, four GEMV operands), the same launcher and
// container. Arm sep = `ggml_gemv_q4_0_zp` (the shipped decode body) then
// `ggml_add_f32` over the bias; arm fused = `ggml_gemv_q4_0_bias` with the
// bias as the 5th input and the ADD's destination as the output. Each arm is
// timed in two blocks (runs each), the second block with the arm order
// REVERSED, so a warm/clock drift cannot favour one arm.
//
// After warmup the two-launch chain's final output and the fused output are
// read back and compared BITWISE (the sim already proved the body against a
// CPU reference at K5120N48; this is the card control), with a non-empty
// guard and a double-precision CPU reference of the same planes. Item 3 (the
// 27B cell) is deliberately NOT here: the 27B band (~3.3 %) cannot resolve
// the pre-registered 0.7-1.0 %.
//
//   GAUDI_GEMV_K       K (default 5120; multiple of 32)
//   GAUDI_GEMV_N       output rows (default 48)
//   GAUDI_GEMV_RUNS    timed runs per block (default 30)
//   GAUDI_GEMV_WARMUP  warmup launches per arm (default 5)
int rung_gemv_bias_perf() {
    const uint32_t k    = gemv_env_u32("GAUDI_GEMV_K", 5120);
    const uint32_t n    = gemv_env_u32("GAUDI_GEMV_N", 48);
    const uint32_t runs = gemv_env_u32("GAUDI_GEMV_RUNS", 30);
    const uint32_t warm = gemv_env_u32("GAUDI_GEMV_WARMUP", 5);
    if (k == 0 || n == 0 || k % 32 != 0 || k > (1u << 20) || n > (1u << 20) || runs == 0) {
        printf("[GEMV BIAS PERF FAIL] bad GAUDI_GEMV_K %u / N %u / RUNS %u (K %% 32)\n", k, n, runs);
        return 1;
    }
    const uint32_t nb    = k / 32;                  // 32-element scale blocks
    const uint32_t n_pad = (n + 255) / 256 * 256;   // the repack's 256-row block
    const uint32_t nrb   = n_pad / 256;             // index-space dim0

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[GEMV BIAS PERF FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // the direct-CS path the rungs measure
    setenv("GGML_GAUDI_BATCH", "0", 1);   // ONE launch per submit, as the rung intends

    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[GEMV BIAS PERF FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    // planes: x_q {k}, x_d {nb}, w_q {n_pad*k/2}, w_d {n_pad,nb}, bias {n},
    // then three f32 outputs (GEMV-only, two-launch final, fused). The outputs
    // are n_pad words wide so a predicated 64-lane store cannot run into the
    // next allocation; the descriptor still says {n, 1}.
    const uint64_t sz_xq   = (uint64_t) k;
    const uint64_t sz_xd   = (uint64_t) nb * 4;
    const uint64_t sz_wq   = (uint64_t) n_pad * (k / 2);
    const uint64_t sz_wd   = (uint64_t) n_pad * nb * 2;
    const uint64_t sz_bias = (uint64_t) n * 4;
    const uint64_t sz_out  = (uint64_t) n_pad * 4;
    uint64_t       va_xq = 0, va_xd = 0, va_wq = 0, va_wd = 0;
    uint64_t       va_bias = 0, va_osep = 0, va_oadd = 0, va_ofus = 0;
    {
        const uint64_t sizes[8] = { sz_xq, sz_xd, sz_wq, sz_wd, sz_bias, sz_out, sz_out, sz_out };
        uint64_t *     vas[8]   = { &va_xq, &va_xd, &va_wq, &va_wd,
                                    &va_bias, &va_osep, &va_oadd, &va_ofus };
        for (int i = 0; i < 8; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {  // alloc failure with free memory = aborted CS
                printf("[GEMV BIAS PERF FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }  // handles leak with the process (bring-up rung)
    }

    // the fixture is the sim test's (kernels/tests/gemv_q4_0_bias_test.cpp):
    // 7-bit signed activation, exact fp16 scales (0.5 / 1.0 / 1.5), signed Q4_0
    // codes, a sign-varying bias, and the host repack's row interleave.
    std::vector<int8_t>   xq(k);
    std::vector<float>    xd(nb);
    std::vector<int8_t>   wq((size_t) n_pad * (k / 2), 0);
    std::vector<uint16_t> wd((size_t) n_pad * nb);
    std::vector<float>    bias(n);
    std::vector<int>      qw((size_t) k * n);
    for (uint32_t kk = 0; kk < k; kk++) {
        xq[kk] = (int8_t) (((kk * 7 + 11) % 61) - 30);
    }
    for (uint32_t b = 0; b < nb; b++) {
        xd[b] = (float) (b % 3) * 0.5f + 0.5f;  // 0.5 / 1.0 / 1.5
    }
    for (uint32_t row = 0; row < n; row++) {
        bias[row] = (float) ((int) (row % 9) - 4) * 0.375f;
    }
    {
        auto f16_bits = [](uint32_t i) -> uint16_t {
            switch (i % 3) {
                case 0: return 0x3800;  // 0.5
                case 1: return 0x3C00;  // 1.0
                default: return 0x3E00; // 1.5
            }
        };
        for (uint32_t row = 0; row < n; row++) {
            for (uint32_t kk = 0; kk < k; kk++) {
                qw[(size_t) row * k + kk] = (int) (((row * 3 + kk * 5) % 16) - 8);
            }
        }
        for (uint32_t row = 0; row < n; row++) {
            const uint32_t blk = row / 256;
            const uint32_t loc = row % 256;
            const uint32_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
            for (uint32_t b = 0; b < nb; b++) {
                wd[(size_t) b * n_pad + row] = f16_bits(row + b);
                for (uint32_t j = 0; j < 16; j++) {
                    const int qlo = qw[(size_t) row * k + b * 32 + j];
                    const int qhi = qw[(size_t) row * k + b * 32 + j + 16];
                    const uint8_t byte = (uint8_t) (((qhi + 8) << 4) | (qlo + 8));
                    wq[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos] = (int8_t) byte;
                }
            }
        }
    }
    if (!(sram_write(fd, s, va_xq, xq.data(), xq.size(), "xq") &&
          sram_write(fd, s, va_xd, xd.data(), xd.size() * 4, "xd") &&
          sram_write(fd, s, va_wq, wq.data(), wq.size(), "wq") &&
          sram_write(fd, s, va_wd, wd.data(), wd.size() * 2, "wd") &&
          sram_write(fd, s, va_bias, bias.data(), bias.size() * 4, "bias"))) {
        printf("[GEMV BIAS PERF FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[GEMV BIAS PERF FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    // arm sep, launch 1: the shipped decode body, descriptor exactly as
    // gaudi-ops.cpp builds it for Q4_0 at n_tok=1 (tensors[4] = dst).
    gaudi_launch_desc d_sep = {};
    d_sep.kernel_name    = "ggml_gemv_q4_0_zp";
    d_sep.index_space[0] = nrb;
    d_sep.index_space[1] = 1;
    d_sep.tensors[0]     = { va_xq, { k, 1, 0, 0, 0 }, 1, {} };
    d_sep.tensors[1]     = { va_xd, { nb, 1, 0, 0, 0 }, 4, {} };
    d_sep.tensors[2]     = { va_wq, { n_pad * (k / 2), 0, 0, 0, 0 }, 1, {} };
    d_sep.tensors[3]     = { va_wd, { n_pad, nb, 0, 0, 0 }, 2, {} };
    d_sep.tensors[4]     = { va_osep, { n, 1, 0, 0, 0 }, 4, {} };
    d_sep.n_inputs       = 4;
    d_sep.n_outputs      = 1;

    // arm sep, launch 2: ggml_add_f32 over the 48-f32 (192 B) bias, the
    // desc_add_flat geometry (one work item per 64 lanes).
    gaudi_launch_desc d_add = {};
    d_add.kernel_name    = "ggml_add_f32";
    d_add.index_space[0] = (n + 63) / 64;
    d_add.tensors[0]     = { va_osep, { n, 0, 0, 0, 0 }, 4, {} };
    d_add.tensors[1]     = { va_bias, { n, 0, 0, 0, 0 }, 4, {} };
    d_add.tensors[2]     = { va_oadd, { n, 0, 0, 0, 0 }, 4, {} };
    d_add.n_inputs       = 2;
    d_add.n_outputs      = 1;

    // arm fused: the dispatch's exact rename (gaudi-ops.cpp:2451-2459) -- the
    // held GEMV descriptor with tensors[4] reassigned to the bias, the ADD's
    // destination as tensors[5]. Five inputs, one output: no fifth slot
    // beyond the bias, no second pass over the bias plane.
    gaudi_launch_desc d_fus = d_sep;
    d_fus.kernel_name    = "ggml_gemv_q4_0_bias";
    d_fus.tensors[4]     = { va_bias, { n, 0, 0, 0, 0 }, 4, {} };
    d_fus.tensors[5]     = { va_ofus, { n, 1, 0, 0, 0 }, 4, {} };
    d_fus.n_inputs       = 5;
    d_fus.n_outputs      = 1;

    printf("[GEMV BIAS PERF] K=%u N=%u n_pad=%u nrb=%u runs=%u/block blocks=2 warmup=%u\n", k, n,
           n_pad, nrb, runs, warm);

    auto launch_sep = [&]() -> bool {
        return l->launch(d_sep) == 0 && l->launch(d_add) == 0;
    };
    auto launch_fus = [&]() -> bool { return l->launch(d_fus) == 0; };

    for (uint32_t i = 0; i < warm; i++) {
        if (!launch_sep() || !launch_fus()) {
            printf("[GEMV BIAS PERF FAIL] warmup launch %u\n", i);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
    }

    // item 1, the exactness control: the fused output must equal the
    // two-launch fl(acc) + b BITWISE, on a non-empty fixture. The GEMV-only
    // plane must differ from the chain's output (else the bias add is a no-op
    // and the comparison proves nothing).
    std::vector<float> o_sep(n_pad, 0.0f), o_add(n_pad, 0.0f), o_fus(n_pad, 0.0f);
    double             ref_max_rel = 0.0;
    {
        if (!launch_sep() || !launch_fus()) {
            printf("[GEMV BIAS PERF FAIL] control launch\n");
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        if (!sram_read(fd, s, va_osep, o_sep.data(), (size_t) n * 4) ||
            !sram_read(fd, s, va_oadd, o_add.data(), (size_t) n * 4) ||
            !sram_read(fd, s, va_ofus, o_fus.data(), (size_t) n * 4)) {
            printf("[GEMV BIAS PERF FAIL] control readback\n");
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        uint32_t nonzero = 0, biased = 0, diff = 0;
        for (uint32_t i = 0; i < n; i++) {
            nonzero += o_add[i] != 0.0f;
            biased  += o_add[i] != o_sep[i];
            diff    += o_add[i] != o_fus[i];
        }
        // independent oracle: the same integer block sums, double accumulation.
        // Two references, because the two arms store different things: the sep
        // arm's first launch stores fl(acc) (the GEMV-only plane), the chain's
        // final and the fused store fl(acc) + b in the two-launch order.
        std::vector<double> ref_acc(n, 0.0), ref_b(n, 0.0);
        for (uint32_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint32_t b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (uint32_t kk = 0; kk < 32; kk++) {
                    isum += qw[(size_t) row * k + b * 32 + kk] * (int) xq[b * 32 + kk];
                }
                const double wsc = (double) ((uint32_t) (row + b) % 3 == 0 ? 0.5
                                             : (uint32_t) (row + b) % 3 == 1 ? 1.0 : 1.5);
                acc += (double) isum * wsc * (double) xd[b];
            }
            ref_acc[row] = acc;
            ref_b[row]   = acc + (double) bias[row];
        }
        uint32_t bad_sep = 0, bad_add = 0, bad_fus = 0;
        for (uint32_t i = 0; i < n; i++) {
            const double tol_sep = 1e-5 * std::fabs(ref_acc[i]) + 1e-2;
            const double tol_b   = 1e-5 * std::fabs(ref_b[i]) + 1e-2;
            if (std::fabs((double) o_sep[i] - ref_acc[i]) > tol_sep) bad_sep++;
            if (std::fabs((double) o_add[i] - ref_b[i]) > tol_b) bad_add++;
            if (std::fabs((double) o_fus[i] - ref_b[i]) > tol_b) bad_fus++;
            if (std::fabs(ref_b[i]) > 0.0) {
                const double rel = std::fabs((double) o_fus[i] - ref_b[i]) / std::fabs(ref_b[i]);
                ref_max_rel = rel > ref_max_rel ? rel : ref_max_rel;
            }
        }
        printf("[GEMV BIAS PERF EXACT] two-launch vs fused: %u/%u differ | nonempty %u/%u | "
               "bias-changed %u/%u | vs CPU ref (double): gemv %u, chain %u, fused %u bad, "
               "max rel %.2e\n", diff, n, nonzero, n, biased, n, bad_sep, bad_add, bad_fus,
               ref_max_rel);
        if (nonzero != n || biased == 0) {
            printf("[GEMV BIAS PERF EXACT FAIL] empty or bias-neutral fixture\n");
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        if (diff != 0 || bad_sep != 0 || bad_add != 0 || bad_fus != 0) {
            printf("[GEMV BIAS PERF EXACT FAIL] %u/%u elements differ\n", diff, n);
            for (uint32_t i = 0; i < n; i++) {
                if (o_add[i] != o_fus[i] && i < 8) {
                    printf("  [%u] two-launch=%g fused=%g\n", i, o_add[i], o_fus[i]);
                }
            }
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        printf("[GEMV BIAS PERF EXACT PASS] fused == two-launch bitwise (%u/%u)\n", n, n);
    }

    // timing: two blocks per arm, the second with the order reversed. `us` is
    // chrono around the WHOLE pair, so the sep arm's number includes both
    // launches and both enqueues -- exactly the population the census priced.
    auto run_block = [&](bool fused, std::vector<double> & us) -> bool {
        us.clear();
        us.reserve(runs);
        for (uint32_t i = 0; i < runs; i++) {
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = fused ? launch_fus() : launch_sep();
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok) {
                printf("[GEMV BIAS PERF FAIL] timed launch %u (%s)\n", i, fused ? "fused" : "sep");
                return false;
            }
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        return true;
    };
    auto p90 = [](std::vector<double> sorted) -> double {
        const size_t i = (size_t) ((sorted.size() * 9 + 9) / 10) - 1;  // nearest rank
        return sorted[i < sorted.size() ? i : sorted.size() - 1];
    };
    auto report = [&](const char * tag, const std::vector<double> & us) {
        std::vector<double> v = us;
        std::sort(v.begin(), v.end());
        printf("[GEMV BIAS PERF arm=%s] runs %zu | median %.3f us/pair | min %.3f | p90 %.3f\n",
               tag, v.size(), v[v.size() / 2], v.front(), p90(v));
    };

    std::vector<double> sep1, fus1, fus2, sep2;
    if (!run_block(false, sep1) || !run_block(true, fus1) || !run_block(true, fus2) ||
        !run_block(false, sep2)) {
        delete l;
        hlthunk_close(fd);
        return 1;
    }
    delete l;
    hlthunk_close(fd);
    report("sep.block1", sep1);
    report("fused.block1", fus1);
    report("fused.block2", fus2);
    report("sep.block2", sep2);

    std::vector<double> sep_all = sep1, fus_all = fus1;
    sep_all.insert(sep_all.end(), sep2.begin(), sep2.end());
    fus_all.insert(fus_all.end(), fus2.begin(), fus2.end());
    report("sep", sep_all);
    report("fused", fus_all);
    std::sort(sep_all.begin(), sep_all.end());
    std::sort(fus_all.begin(), fus_all.end());
    const double sep_med = sep_all[sep_all.size() / 2];
    const double fus_med = fus_all[fus_all.size() / 2];
    const double delta   = sep_med > 0.0 ? 100.0 * (sep_med - fus_med) / sep_med : 0.0;
    printf("[GEMV BIAS PERF] separation %.3f us/pair = %.2f %% of the two-launch chain "
           "(%s the 15 %% gate)\n", sep_med - fus_med, delta,
           delta >= 15.0 ? "CLEARS" : "MISSES");
    return delta >= 15.0 ? 0 : 2;  // exit 2 = measured, separation under the gate
}

// ⓜ stream_probe — T6/T7: the load-pipe ceiling, and the paper's TRIAD replica.
//
// Two questions that every bandwidth decision in the catalogue is priced off
// (h4-oracle-notes §22.1), neither of which our GEMV kernels can answer because
// they always issue two loads per 256-byte payload:
//
//   mode=load   stream_load   ONE load stream  -> is the documented 256 B / 4
//                                                 cycles pipe (~115 GB/s/TPC at
//                                                 1.8 GHz) reachable at all?
//   mode=triad  stream_triad  TWO loads + store -> does our path reproduce the
//                                                 paper's ~165 GB/s single-TPC
//                                                 TRIAD and ~2.0 TB/s aggregate
//                                                 at 11-15 TPCs, or cap near
//                                                 our ~500 GB/s wall?
//
// Both stream a {K, rows} f32 plane row-by-row (>=256 B granularity, no unroll
// beyond the row loop), so GB/s here is comparable to the paper's numbers.
// The mask is chosen per invocation (GAUDI_STREAM_DCORE_MASK) and `parts` is
// pinned to the TPC count so the per-phase policy does not cap the sweep.
int rung_stream_probe() {
    const char * mode = getenv("GAUDI_STREAM_MODE");
    if (mode == nullptr || mode[0] == '\0') {
        mode = "triad";
    }
    const bool     triad = strcmp(mode, "triad") == 0;
    const bool     load  = strcmp(mode, "load") == 0;
    const uint32_t k     = gemv_env_u32("GAUDI_STREAM_K", 14336);
    const uint32_t n     = gemv_env_u32("GAUDI_STREAM_N", 4096);
    const uint32_t runs  = gemv_env_u32("GAUDI_STREAM_RUNS", 10);
    const uint32_t warm  = gemv_env_u32("GAUDI_STREAM_WARMUP", 3);
    // h84 (T19): 0 = the shipped dense stream_load body; > 0 = the strided
    // probe, whose payload spacing is that many f32 elements (mode=load only).
    const uint32_t stride = gemv_env_u32("GAUDI_STREAM_STRIDE", 0);
    if (!triad && !load) {
        printf("[STREAM FAIL] GAUDI_STREAM_MODE must be load|triad (got '%s')\n", mode);
        return 1;
    }
    const bool stride_arm = stride != 0;
    if (stride_arm) {
        if (!load) {
            printf("[STREAM FAIL] GAUDI_STREAM_STRIDE=%u applies to mode=load only (got '%s')\n",
                   stride, mode);
            return 1;
        }
        if (stride % 64 != 0) {
            printf("[STREAM FAIL] GAUDI_STREAM_STRIDE=%u must be a multiple of 64 (f32 elements)\n",
                   stride);
            return 1;
        }
        // the eight-payload block needs 8*stride <= K; compare in 64 bits so a
        // huge stride cannot wrap
        if ((uint64_t) stride * 8u > (uint64_t) k) {
            printf("[STREAM FAIL] GAUDI_STREAM_STRIDE=%u needs 8*stride <= K (K=%u)\n", stride, k);
            return 1;
        }
    }
    if (k == 0 || n == 0 || k % 64 != 0 || runs == 0) {
        printf("[STREAM FAIL] bad shape K=%u (%%64) N=%u runs=%u\n", k, n, runs);
        return 1;
    }

    // the launcher reads the mask at construction; parts is pinned so the
    // per-phase policy (decode -> 12) cannot cap the sweep
    const char * mask_env = getenv("GAUDI_STREAM_DCORE_MASK");
    if (mask_env != nullptr && mask_env[0] != '\0') {
        setenv("GGML_GAUDI_TPC_DCORE_MASK", mask_env, 1);
    }
    char parts_env[16];
    const uint32_t mask = mask_env != nullptr && mask_env[0] != '\0'
                              ? (uint32_t) strtoul(mask_env, nullptr, 0) & 0xFu
                              : gemv_env_u32("GAUDI_STREAM_DCORE_MASK_DEFAULT", 0xFu);
    uint32_t tpc_count = 0;
    for (uint32_t b = 0; b < 4; b++) {
        tpc_count += ((mask >> b) & 1u) * 6u;
    }
    const uint32_t parts = gemv_env_u32("GAUDI_STREAM_PARTS", tpc_count);
    snprintf(parts_env, sizeof(parts_env), "%u", parts);
    setenv("GGML_GAUDI_TPC_PARTS", parts_env, 1);

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[STREAM FAIL] open\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // same direct-CS path the rungs use
    // batch mode (the backend default since S11) queues launches into passes and
    // only submits them at a graph boundary, which a bare rung never reaches --
    // the launch returns, the work has not run, and the readback is garbage.
    // Rungs measure single launches, so they must stay on the per-op path.
    setenv("GGML_GAUDI_BATCH", "0", 1);

    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[STREAM FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint64_t plane_bytes = (uint64_t) k * n * 4;
    uint64_t       a_va = 0, b_va = 0, c_va = 0;
    const int      nbuf = triad ? 3 : 2;  // load mode: streamed plane + output
    {
        const uint64_t sizes[3] = { plane_bytes, plane_bytes, plane_bytes };
        uint64_t *     vas[3]   = { &a_va, &b_va, &c_va };
        for (int i = 0; i < nbuf; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[STREAM FAIL] DRAM alloc %d\n", i);
                hlthunk_close(fd);
                return 1;
            }
        }
    }
    const uint64_t c_out_va = triad ? c_va : b_va;

    // stride arm (h84): the k-step is a one-element f32 plane the kernel reads
    // once per work item, so one ELF sweeps every stride on the card
    uint64_t sparam_va = 0;
    if (stride_arm) {
        const uint64_t h = hlthunk_device_memory_alloc(fd, 4, 0, true, false);
        sparam_va        = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
        if (sparam_va == 0) {
            printf("[STREAM FAIL] DRAM alloc sparam\n");
            hlthunk_close(fd);
            return 1;
        }
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[STREAM FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    // deterministic planes: a = row + k/64, b = 1, so c = a + 1 is exact in f32
    {
        std::vector<float> a((size_t) k * n), b((size_t) k * n, 1.0f);
        for (uint32_t row = 0; row < n; row++) {
            for (uint32_t kk = 0; kk < k; kk++) {
                a[(size_t) row * k + kk] = (float) row + (float) (kk / 64);
            }
        }
        if (!s.copy_h2d_direct(a_va, a.data(), a.size() * 4)) {
            printf("[STREAM FAIL] staging a\n");
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        if (triad && !s.copy_h2d_direct(b_va, b.data(), b.size() * 4)) {
            printf("[STREAM FAIL] staging b\n");
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        if (stride_arm) {
            const float sval = (float) stride;
            if (!s.copy_h2d_direct(sparam_va, &sval, sizeof(sval))) {
                printf("[STREAM FAIL] staging sparam\n");
                delete l;
                hlthunk_close(fd);
                return 1;
            }
        }
    }

    gaudi_launch_desc d = {};
    const char * const   stream_alias = triad ? "triad" : (stride_arm ? "stride" : "load");
    const std::string kname = probe_body_by_alias(PF_STREAM, stream_alias)->kernel;
    d.kernel_name    = kname.c_str();
    d.index_space[0] = n;  // one work item per row
    d.tensors[0]     = { a_va, { k, n, 0, 0, 0 }, 4, {} };
    if (triad) {
        d.tensors[1] = { b_va, { k, n, 0, 0, 0 }, 4, {} };
        d.tensors[2] = { c_va, { k, n, 0, 0, 0 }, 4, {} };
        d.n_inputs   = 2;
        d.n_outputs  = 1;
    } else if (stride_arm) {
        // weight {K,n} + the k-step scalar, one output; the loader resolves
        // ggml_stream_stride to stream_stride_gaudi2.o
        d.tensors[1] = { sparam_va, { 1, 0, 0, 0, 0 }, 4, {} };
        d.tensors[2] = { c_out_va, { (uint32_t) (n * 64), 0, 0, 0, 0 }, 4, {} };
        d.n_inputs   = 2;
        d.n_outputs  = 1;
    } else {
        d.tensors[1] = { c_out_va, { (uint32_t) (n * 64), 0, 0, 0, 0 }, 4, {} };
        d.n_inputs   = 1;
        d.n_outputs  = 1;
    }

    // staging readback (GAUDI_STREAM_DEBUG=1): the probe is worthless if the
    // planes are not where the descriptor says, and a wrong-address launch looks
    // exactly like a slow one
    if (gemv_env_u32("GAUDI_STREAM_DEBUG", 0) != 0) {
        float probe[4] = { 0, 0, 0, 0 };
        for (int i = 0; i < nbuf; i++) {
            const uint64_t vas[3] = { a_va, b_va, c_va };
            if (!sram_read(fd, s, vas[i], probe, sizeof(probe))) {
                printf("[STREAM] debug readback buf %d failed\n", i);
                continue;
            }
            printf("[STREAM] debug buf %d @0x%llx: %g %g %g %g\n", i,
                   (unsigned long long) vas[i], probe[0], probe[1], probe[2], probe[3]);
        }
        // ... and deep in the plane: a truncated staging copy (the 32 KB chunk
        // path) looks exactly like a correct first row and garbage everywhere
        const uint64_t mid = (uint64_t) (n / 2) * k * 4;
        for (int i = 0; i < nbuf; i++) {
            const uint64_t vas[3] = { a_va, b_va, c_va };
            if (!sram_read(fd, s, vas[i] + mid, probe, sizeof(probe))) {
                printf("[STREAM] debug readback buf %d (row %u) failed\n", i, n / 2);
                continue;
            }
            printf("[STREAM] debug buf %d row %u: %g %g %g %g\n", i, n / 2, probe[0], probe[1],
                   probe[2], probe[3]);
        }
    }

    // stride arm (h84): bytes actually read per row are the payloads the dense
    // eight-stream block touches plus the tail, so GB/s stays comparable across
    // arms instead of charging the sequential formula for a sparse walk
    uint64_t payloads_per_row = 0;
    if (stride_arm) {
        // the hot loop reads eight payloads per 8*s block; the tail loop in the
        // kernel steps by `s` (not 64) and runs while k + 64 <= K, so it issues
        // (rem-64)/s + 1 payloads and none when rem < 64 -- charging rem/64
        // would over-count traffic (and inflate GB/s) at every stride > 64.
        const uint64_t block = (uint64_t) 8u * stride;
        const uint64_t rem   = k % block;
        payloads_per_row = (k / block) * 8u + (rem >= 64u ? (rem - 64u) / stride + 1u : 0u);
    }
    const double traffic = stride_arm ? (double) n * (double) payloads_per_row * 256.0
                                      : triad ? 3.0 * plane_bytes : (double) plane_bytes;
    if (stride_arm) {
        printf("[STREAM] mode=%s stride=%u K=%u N=%u parts=%u mask=0x%x runs=%u warmup=%u"
               " | payload %.2f MB, traffic %.2f MB/run, payloads/row %llu\n",
               mode, stride, k, n, parts, mask, runs, warm, plane_bytes / 1e6, traffic / 1e6,
               (unsigned long long) payloads_per_row);
    } else {
        printf("[STREAM] mode=%s K=%u N=%u parts=%u mask=0x%x runs=%u warmup=%u"
               " | payload %.2f MB, traffic %.2f MB/run\n",
               mode, k, n, parts, mask, runs, warm, plane_bytes / 1e6, traffic / 1e6);
    }

    for (uint32_t i = 0; i < warm; i++) {
        if (l->launch(d) != 0) {
            printf("[STREAM FAIL] warmup launch %u\n", i);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
    }

    {  // spot-check: a probe that only reports GB/s can stream wrong arithmetic
        // One 256-byte window per row (4 rows), not 4 whole rows: a single
        // LIN_DMA above ~192 KB does not complete (h4-oracle-notes §7), so a
        // 229 KB readback returns garbage and would fail a correct kernel.
        uint32_t bad = 0;
        for (uint32_t row = 0; row < 4; row++) {
            std::vector<float> got(64, 0.0f);
            if (!sram_read(fd, s, c_out_va + (uint64_t) row * k * 4, got.data(), 64 * sizeof(float))) {
                printf("[STREAM FAIL] spot-check readback (row %u)\n", row);
                delete l;
                hlthunk_close(fd);
                return 1;
            }
            for (uint32_t kk = 0; kk < 64; kk++) {
                // first 64 lanes of a row: a = row + 0, b = 1
                const float want = triad ? (float) row + 1.0f : 0.0f;
                if (triad && fabsf(got[kk] - want) > 1e-3f) {
                    if (bad < 6) {
                        printf("  [%u,%u] got=%g want %g\n", row, kk, got[kk], want);
                    }
                    bad++;
                }
            }
        }
        printf("[STREAM %s] spot-check (%s)\n", bad == 0 ? "PASS" : "FAIL",
               triad ? "first 64 lanes of rows 0-3 vs host sum" : "not applicable in load mode");
        if (triad && bad != 0) {
            delete l;
            hlthunk_close(fd);
            return 1;
        }
    }

    timing::get().reset();
    std::vector<double> us(runs);
    for (uint32_t i = 0; i < runs; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = l->launch(d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[STREAM FAIL] timed launch %u\n", i);
            delete l;
            hlthunk_close(fd);
            return 1;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    const double med   = us[us.size() / 2];
    const double gbps  = traffic / (med * 1e-6) / 1e9;
    const double per_t = gbps / (double) (parts == 0 ? 1 : parts);
    printf("[STREAM] median %.1f us/run (min %.1f max %.1f) | %.1f GB/s total,"
           " %.1f GB/s/TPC (%u parts) | %.2f GFLOPS\n",
           med, us.front(), us.back(), gbps, per_t, parts,
           triad ? 2.0 * k * n / med / 1e3 : 0.0);
    delete l;
    hlthunk_close(fd);
    printf("[STREAM PASS]\n");
    return 0;
}

// ---------------------------------------------------------------------------
// h86 / T20 — read the hardware's own performance interface (BMON / SPMU).
//
// Both are coresight components behind the *same* debug ioctl as SET_MODE /
// SCHED_SUBMIT_BUF / READBLOCK, and the shim's hlthunk_debug is a plain
// pass-through (gaudi-hlthunk-shim.cpp), so this probe needed header constants
// and a caller, not a shim change. What the card's own driver does with each
// op was read off the DKMS source the deb ships (habanalabs-dkms 1.24.1-482:
// gaudi2/gaudi2_coresight.c + common/habanalabs_ioctl.c) — the parts that decide
// whether a measurement is even possible:
//
//   * both ops are EPERM unless the device is in debug mode
//     (hl_debug_op_requires_debug -> hdev->in_debug), so SET_MODE {enable=1}
//     must come first, exactly as gaudi_cfg_read does;
//   * `enable` selects the phase: 1 = configure from the input struct,
//     0 = stop/read;
//   * BMON's handler (gaudi2_config_bmon) never touches params->output.
//     enable=1 programs start/mask (regions 0-1), start/end (regions 2-3),
//     bw_win, win_capture, id and control, then starts the monitor; enable=0
//     clears it. The counters leave the chip only through the coresight trace
//     sink (ETF/ETR + HL_DEBUG_OP_FETCH_TRACE), which is out of scope here. So
//     rc=0 proves the window was accepted, not a byte count — the rung says
//     that instead of printing a zero it cannot interpret;
//   * SPMU's enable=0 branch really does copy counters back: output_size/8 u64
//     words = [event counters...][PMOVSSET overflow][64-bit cycle count], with
//     events_num = N-2 <= 6 (SPMU_MAX_COUNTERS). That one is a measurement.
//
// The reg_idx that selects the component instance comes from the driver's own
// table (include/gaudi2/gaudi2_coresight.h @ 1.24.1-482). dcore0 exposes 7
// TPCs and dcore1-3 expose 6 each, so the per-dcore bases are not uniform:
//   BMON: DCORE0_TPC0_EML_0 = 0, DCORE1 = 28, DCORE2 = 52, DCORE3 = 76
//         (+ 4*tpc + bmon, bmon 0..3; the NIC DBG bmons start at 313)
//   SPMU: DCORE0_TPC0_EML   = 0, DCORE1 =  7, DCORE2 = 13, DCORE3 = 19
//         (+ tpc); HBM0_MC0_CS = 101, one per memory controller (HBM0..5,
//         MC0/1) — the only blocks that see HBM traffic rather than one EML.
//
// One window / one event set per invocation; every knob is an env var so an arm
// is a command line, never a source change.
// ---------------------------------------------------------------------------

static uint32_t bmon_reg_for_dcore(uint32_t dcore) {
    static const uint32_t base[4] = { 0, 28, 52, 76 };
    return base[dcore & 3u];
}

static uint32_t spmu_reg_for_dcore(uint32_t dcore) {
    static const uint32_t base[4] = { 0, 7, 13, 19 };
    return base[dcore & 3u];
}

static uint64_t counters_env_u64(const char * name, uint64_t def) {
    if (const char * v = getenv(name); v != nullptr && v[0] != '\0') {
        return strtoull(v, nullptr, 0);
    }
    return def;
}

// named outcome of a failed debug ioctl: hlthunk_debug is a straight
// DRM_IOCTL_HL_DEBUG pass-through, so errno is the driver's
static const char * counters_errno_name(int e) {
    switch (e) {
        case 0:     return "ok";
        case EPERM: return "EPERM: not in debug mode, or the driver refused the op";
        case EINVAL: return "EINVAL: op/reg_idx not implemented on this device+driver";
        case ENOTTY: return "ENOTTY: ioctl not routed to the debug handler";
        case EBUSY: return "EBUSY: device not operational, or a debug session is busy";
        case EFAULT: return "EFAULT: input/output buffer not readable";
#ifdef EOPNOTSUPP
        case EOPNOTSUPP: return "EOPNOTSUPP: not supported on this device+driver";
#endif
        default:    return "unexpected errno";
    }
}

// BMON and SPMU share one stimulus: the shipped stream_load over a known plane,
// staged and launched exactly as rung_stream_probe does, so the counters and
// the wall-time byte rate come out of the same invocation.
struct counters_fixture {
    int               fd         = -1;
    launcher *        l          = nullptr;
    std::string       kname      = "ggml_stream_load";
    gaudi_launch_desc d          = {};
    uint64_t          plane_bytes = 0;
    uint64_t          window_va  = 0;  // the staged weight plane (the BMON window)
    uint64_t          output_va  = 0;
    uint32_t          mask       = 0;
    uint32_t          parts      = 0;
    uint32_t          dcore      = 0;
    uint32_t          warm       = 0;
};

static void counters_fixture_close(counters_fixture & f) {
    delete f.l;
    f.l = nullptr;
    if (f.fd >= 0) {
        hlthunk_close(f.fd);
        f.fd = -1;
    }
}

static bool counters_fixture_open(counters_fixture & f, const char * tag) {
    const uint32_t k = gemv_env_u32("GAUDI_STREAM_K", 14336);
    const uint32_t n = gemv_env_u32("GAUDI_STREAM_N", 4096);
    f.warm           = gemv_env_u32("GAUDI_STREAM_WARMUP", 3);
    if (k == 0 || n == 0 || k % 64 != 0) {
        printf("[%s FAIL] bad shape K=%u (%%64) N=%u\n", tag, k, n);
        return false;
    }

    // the launcher reads the mask at construction; parts is pinned so the
    // per-phase policy (decode -> 12) cannot cap the arm
    const char * mask_env = getenv("GAUDI_STREAM_DCORE_MASK");
    if (mask_env != nullptr && mask_env[0] != '\0') {
        setenv("GGML_GAUDI_TPC_DCORE_MASK", mask_env, 1);
    }
    f.mask = mask_env != nullptr && mask_env[0] != '\0'
                 ? (uint32_t) strtoul(mask_env, nullptr, 0) & 0xFu
                 : 0xFu;
    uint32_t tpc_count = 0;
    for (uint32_t b = 0; b < 4; b++) {
        tpc_count += ((f.mask >> b) & 1u) * 6u;
    }
    f.parts = gemv_env_u32("GAUDI_STREAM_PARTS", tpc_count);
    char parts_env[16];
    snprintf(parts_env, sizeof(parts_env), "%u", f.parts);
    setenv("GGML_GAUDI_TPC_PARTS", parts_env, 1);
    for (uint32_t b = 0; b < 4; b++) {
        if ((f.mask >> b) & 1u) {
            f.dcore = b;
            break;
        }
    }

    f.fd = open_device_retry();
    if (f.fd < 0) {
        printf("[%s FAIL] open\n", tag);
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // same direct-CS path the rungs use
    setenv("GGML_GAUDI_BATCH", "0", 1);   // rungs measure single launches

    hlthunk_session & s = gaudi_session_for_fd(f.fd);
    if (!s.ok()) {
        printf("[%s FAIL] session attach\n", tag);
        counters_fixture_close(f);
        return false;
    }

    f.plane_bytes = (uint64_t) k * n * 4;
    const uint64_t ha = hlthunk_device_memory_alloc(f.fd, f.plane_bytes, 0, true, false);
    f.window_va       = ha != 0 ? hlthunk_device_memory_map(f.fd, ha, 0) : 0;
    const uint64_t ho = hlthunk_device_memory_alloc(f.fd, f.plane_bytes, 0, true, false);
    f.output_va       = ho != 0 ? hlthunk_device_memory_map(f.fd, ho, 0) : 0;
    if (f.window_va == 0 || f.output_va == 0) {
        printf("[%s FAIL] DRAM alloc\n", tag);
        counters_fixture_close(f);
        return false;
    }

    f.l = create_hlthunk_launcher(f.fd);
    if (f.l == nullptr) {
        printf("[%s FAIL] launcher\n", tag);
        counters_fixture_close(f);
        return false;
    }

    // deterministic plane, as rung_stream_probe stages it
    std::vector<float> a((size_t) k * n);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t kk = 0; kk < k; kk++) {
            a[(size_t) row * k + kk] = (float) row + (float) (kk / 64);
        }
    }
    if (!s.copy_h2d_direct(f.window_va, a.data(), a.size() * 4)) {
        printf("[%s FAIL] staging\n", tag);
        counters_fixture_close(f);
        return false;
    }

    f.d.kernel_name    = f.kname.c_str();
    f.d.index_space[0] = n;  // one work item per row
    f.d.tensors[0]     = { f.window_va, { k, n, 0, 0, 0 }, 4, {} };
    f.d.tensors[1]     = { f.output_va, { (uint32_t) (n * 64), 0, 0, 0, 0 }, 4, {} };
    f.d.n_inputs       = 1;
    f.d.n_outputs      = 1;
    return true;
}

// launch n times; median/min/max wall us. False on a launch error. n == 0 is
// the warmup call (no statistics requested).
static bool counters_fixture_run(counters_fixture & f, uint32_t n, const char * tag,
                                 double * med, double * lo, double * hi) {
    if (n == 0) {
        return true;
    }
    std::vector<double> us(n);
    for (uint32_t i = 0; i < n; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = f.l->launch(f.d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[%s FAIL] launch %u\n", tag, i);
            return false;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    if (med != nullptr) {
        *med = us[us.size() / 2];
    }
    if (lo != nullptr) {
        *lo = us.front();
    }
    if (hi != nullptr) {
        *hi = us.back();
    }
    return true;
}

// ⑧ bmon_probe (h86 / T20) — the address-range bus monitor.
//
// Encoding, one window per invocation:
//   region 0  start_addr0 = GAUDI_BMON_WIN  (default: the staged plane's VA)
//             addr_mask0  = GAUDI_BMON_MASK (default: ~0, whole address space —
//                           the block's mask/compare semantics are not
//                           documented in the KMD, so this is the arm to sweep)
//   regions 1-3 zeroed (start == end == 0: disabled)
//   bw_win / win_capture / id / control from GAUDI_BMON_BWWIN / _WINCAP / _ID /
//   _CTRL (default 0 — the vendor profiler's starting point is not in the source)
//
// Reads back through the ioctl are structurally impossible on this driver (see
// the block comment); the rung therefore prints the wall-time rate and the
// counter as n/a, and GAUDI_BMON_CFG_BASE=<cfg addr> opts into a READBLOCK dump
// of the BMON block's own registers (0x12345 is marked because it may be a real
// value) as the only other observation path this shim has.
int rung_bmon_probe() {
    const uint32_t runs = gemv_env_u32("GAUDI_BMON_RUNS", 100);
    if (runs == 0) {
        printf("[BMON FAIL] GAUDI_BMON_RUNS=0\n");
        return 1;
    }

    counters_fixture f;
    if (!counters_fixture_open(f, "BMON")) {
        return 1;
    }

    const uint32_t reg     = gemv_env_u32("GAUDI_BMON_REG", bmon_reg_for_dcore(f.dcore));
    const uint64_t win     = counters_env_u64("GAUDI_BMON_WIN", f.window_va);
    const uint64_t wmask   = counters_env_u64("GAUDI_BMON_MASK", ~0ull);
    const uint32_t bwwin   = gemv_env_u32("GAUDI_BMON_BWWIN", 0);
    const uint32_t wincap  = gemv_env_u32("GAUDI_BMON_WINCAP", 0);
    const uint32_t src_id  = gemv_env_u32("GAUDI_BMON_ID", 0);
    const uint32_t ctrl    = gemv_env_u32("GAUDI_BMON_CTRL", 0);
    const uint64_t cfgbase = counters_env_u64("GAUDI_BMON_CFG_BASE", 0);
    const uint32_t cfgwords = gemv_env_u32("GAUDI_BMON_CFG_WORDS", 8);

    printf("[BMON] reg_idx %u (dcore %u, TPC EML bus monitor), window 0x%llx mask 0x%llx,"
           " bw_win 0x%x win_capture 0x%x id %u control 0x%x | plane %.2f MB, %u launches,"
           " parts %u mask 0x%x\n",
           reg, f.dcore, (unsigned long long) win, (unsigned long long) wmask, bwwin, wincap,
           src_id, ctrl, f.plane_bytes / 1e6, runs, f.parts, f.mask);

    // 1. debug mode first, or the op is rejected with EPERM
    hl_debug_args mode{};
    mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
    mode.enable = 1;
    errno       = 0;
    int rc      = hlthunk_debug(f.fd, &mode);
    const int mode_errno = rc == 0 ? 0 : errno;
    printf("[BMON] SET_MODE enable=1 rc %d errno %d %s\n", rc, mode_errno,
           counters_errno_name(mode_errno));
    if (rc != 0) {
        printf("[BMON FAIL] no debug mode: %s\n", counters_errno_name(mode_errno));
        counters_fixture_close(f);
        return 1;
    }

    // 2. configure and start the monitor
    hl_debug_params_bmon bp{};
    bp.start_addr0 = win;
    bp.addr_mask0  = wmask;
    bp.bw_win      = bwwin;
    bp.win_capture = wincap;
    bp.id          = src_id;
    bp.control     = ctrl;
    hl_debug_args a{};
    a.op         = GAUDI_HL_DEBUG_OP_BMON;
    a.input_ptr  = (uint64_t) (uintptr_t) &bp;
    a.input_size = sizeof(bp);
    a.reg_idx    = reg;
    a.enable     = 1;
    errno        = 0;
    rc           = hlthunk_debug(f.fd, &a);
    const int cfg_errno = rc == 0 ? 0 : errno;
    printf("[BMON] config rc %d errno %d %s\n", rc, cfg_errno, counters_errno_name(cfg_errno));
    if (rc != 0) {
        // a nonzero rc here is the named outcome, not a retry: EINVAL means the
        // op/instance is not implemented on this device+driver
        printf("[BMON FAIL] BMON config rejected — T20 closes on this device with: %s\n",
               counters_errno_name(cfg_errno));
        counters_fixture_close(f);
        return 1;
    }

    // 3. the stimulus: warmup, then the timed launches the counter covers
    if (!counters_fixture_run(f, f.warm, "BMON", nullptr, nullptr, nullptr)) {
        counters_fixture_close(f);
        return 1;
    }
    double med = 0.0, lo = 0.0, hi = 0.0;
    if (!counters_fixture_run(f, runs, "BMON", &med, &lo, &hi)) {
        counters_fixture_close(f);
        return 1;
    }
    const uint64_t probe_bytes = (uint64_t) runs * f.plane_bytes;
    // med is the PER-LAUNCH median, so the rate uses one plane, not runs x plane
    const double   gbps        = (double) f.plane_bytes / (med * 1e-6) / 1e9;

    // 4. "read": on this driver enable=0 clears the block and writes no output
    uint64_t out[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hl_debug_args rd{};
    rd.op          = GAUDI_HL_DEBUG_OP_BMON;
    rd.output_ptr  = (uint64_t) (uintptr_t) out;
    rd.output_size = sizeof(out);
    rd.reg_idx     = reg;
    rd.enable      = 0;
    errno          = 0;
    rc             = hlthunk_debug(f.fd, &rd);
    const int rd_errno = rc == 0 ? 0 : errno;
    printf("[BMON] stop rc %d errno %d %s | output [", rc, rd_errno, counters_errno_name(rd_errno));
    for (int i = 0; i < 8; i++) {
        printf("%s0x%llx", i == 0 ? "" : " ", (unsigned long long) out[i]);
    }
    printf("]\n");

    // 5. optional: the BMON block's own registers through READBLOCK
    if (cfgbase != 0) {
        printf("[BMON] cfg dump @0x%llx:", (unsigned long long) cfgbase);
        for (uint32_t i = 0; i < cfgwords && i < 64u; i++) {
            uint32_t w = 0;
            if (gaudi_cfg_read(f.fd, cfgbase + 4ull * i, &w)) {
                printf(" %s%08x", w == 0x12345u ? "*" : "", w);
            } else {
                printf(" ----");
            }
        }
        printf("  (* = 0x12345, which may be a real value)\n");
    }

    bool any = false;
    for (int i = 0; i < 8; i++) {
        any = any || out[i] != 0;
    }
    printf("[BMON] wall %.1f us/run median (min %.1f max %.1f) -> %.1f GB/s per launch |"
           " N x plane = %.2f MB total\n",
           med, lo, hi, gbps, probe_bytes / 1e6);
    if (any) {
        const double ratio = out[0] != 0 ? (double) out[0] / (double) probe_bytes : 0.0;
        printf("[BMON] counter word0 %llu vs probe traffic %llu bytes -> ratio %.4f\n",
               (unsigned long long) out[0], (unsigned long long) probe_bytes, ratio);
    } else {
        printf("[BMON] counter: n/a — the driver's BMON handler has no output path"
               " (enable=0 clears the block). A zero here is NOT a measurement.\n");
    }
    printf("[BMON PASS] window accepted (config rc 0); counters reach userspace only through"
           " the coresight trace sink (ETF/ETR + HL_DEBUG_OP_FETCH_TRACE)\n");
    counters_fixture_close(f);
    return 0;
}

// h92: the GEMV stimulus for spmu_probe. Built exactly as rung_gemv_perf builds
// it — same knobs, same descriptor, same staging — so the counter and the wall
// time describe the shipped launch rather than a model of it. Two knobs exist
// only here: GAUDI_GEMV_SPLIT (parts, default 1) and GAUDI_GEMV_DCORE_MASK
// (default 0x1). The SPMU counter is TPC0's EML only, so at parts=1 the launch
// runs on dcore0/TPC0 and the counted bytes are the launch's bytes; at parts>1
// it reports roughly one partition's share and "aggregate" is a derived number.
struct spmu_gemv_fixture {
    int               fd      = -1;
    launcher *        l       = nullptr;
    gaudi_launch_desc d       = {};
    std::string       kname;
    uint64_t          x_bytes = 0;  // staged activation plane (one pass)
    uint64_t          w_bytes = 0;  // staged weight plane (read once = the claim)
    uint64_t          out_n   = 0;  // output elements per launch (n, or n*64 for stream)
    uint32_t          k       = 0;
    uint32_t          n       = 0;
    uint32_t          xesz    = 4;
    uint32_t          wesz    = 4;
    uint32_t          parts   = 1;
    uint32_t          mask    = 0x1;
    uint32_t          dcore   = 0;
    uint32_t          warm    = 0;
};

static void spmu_gemv_fixture_close(spmu_gemv_fixture & f) {
    delete f.l;
    f.l = nullptr;
    if (f.fd >= 0) {
        hlthunk_close(f.fd);
        f.fd = -1;
    }
}

static bool spmu_gemv_fixture_open(spmu_gemv_fixture & f, const char * tag) {
    const uint32_t k = gemv_env_u32("GAUDI_GEMV_K", 14336);
    const uint32_t n = gemv_env_u32("GAUDI_GEMV_N", 4096);
    f.warm           = gemv_env_u32("GAUDI_GEMV_WARMUP", 5);
    const char * kernel = getenv("GAUDI_GEMV_KERNEL");
    if (kernel == nullptr || kernel[0] == '\0') {
        kernel = "gemv_f32";
        // same sweep convenience as gemv_perf: variant from GGML_GAUDI_TPC_ROWS
        const uint32_t rr = gemv_env_u32("GGML_GAUDI_TPC_ROWS", 1);
        if (rr == 2 || rr == 4 || rr == 8 || rr == 16) {
            static char rk[24];
            snprintf(rk, sizeof(rk), "gemv_f32_r%u", rr);
            kernel = rk;
        }
    }
    const probe_body_row * body = probe_body_by_alias(PF_GEMV, kernel);
    if (body == nullptr) {
        printf("[%s FAIL] unknown GAUDI_GEMV_KERNEL '%s'\n", tag, kernel);
        return false;
    }
    const bool stream = (body->flags & PB_STREAM) != 0;
    const bool lanes  = (body->flags & PB_LANES) != 0;
    const bool wide   = (body->flags & PB_WIDE) != 0;
    const bool halfw  = (body->flags & PB_HALFW) != 0;
    const bool f16k   = (body->flags & PB_F16) != 0;
    uint32_t   rows   = body->rows != 0 ? body->rows : 1;
    if (k == 0 || n == 0 || k % 64 != 0 || k > (1u << 22) || n > (1u << 22)) {
        printf("[%s FAIL] bad GAUDI_GEMV_K %u / GAUDI_GEMV_N %u (K must be a multiple of 64)\n",
               tag, k, n);
        return false;
    }
    if (lanes && n % 64 != 0) {
        printf("[%s FAIL] gemv_lanes needs N %% 64 == 0, N=%u\n", tag, n);
        return false;
    }
    f.k      = k;
    f.n      = n;
    f.xesz   = wide ? 2u : 4u;
    f.wesz   = (wide || halfw) ? 2u : 4u;
    f.out_n  = stream ? (uint64_t) n * 64 : n;

    // a single-TPC launch is the only attributable form: parts=1
    // (GGML_GAUDI_TPC_PARTS) keeps the whole index space on dcore0/TPC0, where
    // event 5 is read from. GAUDI_GEMV_SPLIT names the same count here as in
    // gemv_probe, but this fixture applies it through the launcher's partition
    // policy, so the descriptor stays gemv_perf's.
    f.parts = gemv_env_u32("GAUDI_GEMV_SPLIT", 1);
    if (f.parts == 0) {
        f.parts = 1;
    }
    f.mask = gemv_env_u32("GAUDI_GEMV_DCORE_MASK", 0x1) & 0xFu;
    if (f.mask == 0) {
        f.mask = 0x1;
    }
    for (f.dcore = 0; f.dcore < 4 && ((f.mask >> f.dcore) & 1u) == 0; f.dcore++) {
    }
    if (f.dcore >= 4) {
        f.dcore = 0;
    }
    char env_buf[24];
    snprintf(env_buf, sizeof(env_buf), "%u", f.parts);
    setenv("GGML_GAUDI_TPC_PARTS", env_buf, 1);
    snprintf(env_buf, sizeof(env_buf), "0x%x", f.mask);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", env_buf, 1);

    f.fd = open_device_retry();
    if (f.fd < 0) {
        printf("[%s FAIL] open\n", tag);
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // same direct-CS path gemv_perf uses
    setenv("GGML_GAUDI_BATCH", "0", 1);   // rungs measure single launches
    hlthunk_session & s = gaudi_session_for_fd(f.fd);
    if (!s.ok()) {
        printf("[%s FAIL] session attach\n", tag);
        spmu_gemv_fixture_close(f);
        return false;
    }

    uint64_t x_va = 0, w_va = 0, o_va = 0;
    f.x_bytes = (uint64_t) k * f.xesz;
    f.w_bytes = (uint64_t) k * n * f.wesz;
    {
        const uint64_t sizes[3] = { f.x_bytes, f.w_bytes, f.out_n * 4 };
        uint64_t *     vas[3]   = { &x_va, &w_va, &o_va };
        for (int i = 0; i < 3; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(f.fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(f.fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[%s FAIL] DRAM alloc %d\n", tag, i);
                spmu_gemv_fixture_close(f);
                return false;
            }
        }  // handles leak with the process (bring-up rung)
    }

    // deterministic data, gemv_perf's fixture: x = 1, w[k,row] = row, {K,N} FCD-first
    std::vector<float> x(k, 1.0f), w((size_t) k * n), o((size_t) f.out_n, -12345.0f);
    for (size_t i = 0; i < w.size(); i++) {
        w[i] = (float) (i / k);
    }
    std::vector<uint16_t> x16, w16;
    auto                  q16 = [&](float v) -> uint16_t {
        return f16k ? (uint16_t) ggml_fp32_to_fp16(v) : ggml_fp32_to_bf16(v).bits;
    };
    if (wide || halfw) {
        if (wide) {
            x16.assign(k, q16(1.0f));
        }
        w16.resize((size_t) k * n);
        for (size_t i = 0; i < w16.size(); i++) {
            w16[i] = q16((float) (i / k));
        }
    }
    if (lanes) {
        // K5: stage N-fastest so the descriptor's dim0 (rows) is contiguous
        std::vector<float> wt((size_t) k * n);
        for (uint32_t row = 0; row < n; row++) {
            for (uint32_t kk = 0; kk < k; kk++) {
                wt[(size_t) kk * n + row] = w[(size_t) row * k + kk];
            }
        }
        w.swap(wt);
    }
    const void * xp = wide ? (const void *) x16.data() : (const void *) x.data();
    const void * wp = (wide || halfw) ? (const void *) w16.data() : (const void *) w.data();
    if (!(sram_write(f.fd, s, x_va, xp, (size_t) f.x_bytes, "x") &&
          sram_write(f.fd, s, w_va, wp, (size_t) f.w_bytes, "w") &&
          sram_write(f.fd, s, o_va, o.data(), o.size() * sizeof(float), "o"))) {
        printf("[%s FAIL] staging\n", tag);
        spmu_gemv_fixture_close(f);
        return false;
    }

    f.l = create_hlthunk_launcher(f.fd);
    if (f.l == nullptr) {
        printf("[%s FAIL] launcher\n", tag);
        spmu_gemv_fixture_close(f);
        return false;
    }
    // 2026-11-11: raw-name override for the f32-family ablation probes (same planes)
    {
        const char * v = getenv("GAUDI_SPMU_GEMV_KERNEL");
        f.kname         = (v != nullptr && v[0] != '\0') ? std::string(v) : std::string("ggml_") + kernel;
    }
    f.d             = {};
    f.d.kernel_name = f.kname.c_str();
    f.d.index_space[0] = lanes ? (n + 63) / 64 : (n + rows - 1) / rows;
    f.d.index_space[1] = 1;  // one column: an unset dim1 empties the kernel's loop
    f.d.tensors[0]     = { x_va, { k, 0, 0, 0, 0 }, f.xesz, {} };
    f.d.tensors[1]     = { w_va, { k, n, 0, 0, 0 }, f.wesz, {} };
    if (lanes) {
        f.d.tensors[1].dims[0]    = n;
        f.d.tensors[1].dims[1]    = k;
        f.d.tensors[1].strides[0] = 1;
        f.d.tensors[1].strides[1] = n;
    }
    f.d.tensors[2] = { o_va, { (uint32_t) f.out_n, 0, 0, 0, 0 }, 4, {} };
    f.d.n_inputs   = 2;
    f.d.n_outputs  = 1;
    printf("[%s] gemv stimulus: kernel=%s K=%u N=%u parts=%u mask=0x%x (dcore %u) warmup %u\n",
           tag, kernel, k, n, f.parts, f.mask, f.dcore, f.warm);
    return true;
}

static bool spmu_gemv_fixture_run(spmu_gemv_fixture & f, uint32_t n, const char * tag, double * med,
                                  double * lo, double * hi) {
    if (n == 0) {
        return true;
    }
    std::vector<double> us(n);
    for (uint32_t i = 0; i < n; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = f.l->launch(f.d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[%s FAIL] launch %u\n", tag, i);
            return false;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    if (med != nullptr) {
        *med = us[us.size() / 2];
    }
    if (lo != nullptr) {
        *lo = us.front();
    }
    if (hi != nullptr) {
        *hi = us.back();
    }
    return true;
}

// h94: the q8_0 stimulus for spmu_probe. Clones rung_q8_perf's fixture — the
// same five planes, the same row-interleaved weight fill and realistic
// magnitudes (which keep the int16 MAC accumulator honest), the same
// first-rows spot-check, and the same descriptor — so event 5 and the wall
// time describe the shipped q8 decode launch. Parts/mask are pinned to 1/0x1:
// the counter reads dcore0/TPC0's EML, so only a single-partition launch is
// attributable. GAUDI_Q8_SPLITK (default 0 = the shipped body) selects the K22
// split-K ELF; GAUDI_Q8_KERNEL would silently override it and is refused.
struct spmu_q8_fixture {
    int               fd      = -1;
    launcher *        l       = nullptr;
    gaudi_launch_desc d       = {};
    std::string       kname;
    uint64_t          xq_bytes = 0;
    uint64_t          xd_bytes = 0;
    uint64_t          wq_bytes = 0;
    uint64_t          wd_bytes = 0;
    uint64_t          o_bytes  = 0;
    uint64_t          x_bytes  = 0;  // xq + xd (the activation, one pass)
    uint32_t          k        = 0;
    uint32_t          n        = 0;
    uint32_t          nb       = 0;
    uint32_t          splitk   = 0;
    uint32_t          parts    = 1;
    uint32_t          mask     = 0x1;
    uint32_t          dcore    = 0;
    uint32_t          warm     = 0;
};

static void spmu_q8_fixture_close(spmu_q8_fixture & f) {
    delete f.l;
    f.l = nullptr;
    if (f.fd >= 0) {
        hlthunk_close(f.fd);
        f.fd = -1;
    }
}

// h108: `shipped_splitk` launches the SHIPPED split-K body
// (ggml_gemv_q8_0_lanes_splitk4, static SPU 37/38 = the binding slot, 1.03x) as
// a separate stimulus. The rung's own split-K arm has always launched the K22
// probe body (ggml_gemv_q8_0_splitk4: 17 words, 5 empty, Load 9/17, 1.89x =
// latency-bound), which is why the T21 `q8 SPLITK=4` column cannot stand in for
// an SPU-bound point. GAUDI_Q8_SPLITK keeps its meaning, so the old columns
// stay comparable.
static bool spmu_q8_fixture_open(spmu_q8_fixture & f, const char * tag,
                                 const bool shipped_splitk = false) {
    // rung_q8_perf lets GAUDI_Q8_KERNEL win over GAUDI_Q8_SPLITK; an inherited
    // value would pin one body and the S=2 vs S=4 A/B would launch the same
    // kernel twice. Refuse rather than clear it, so an A/A cannot masquerade
    // as a measurement.
    const char * q8k = getenv("GAUDI_Q8_KERNEL");
    if (q8k != nullptr && q8k[0] != '\0') {
        printf("[%s FAIL] GAUDI_Q8_KERNEL='%s' is set and would silently override GAUDI_Q8_SPLITK;"
               " unset it so the split-K A/B runs two bodies\n", tag, q8k);
        return false;
    }
    const uint32_t k = gemv_env_u32("GAUDI_Q8_K", 14336);
    const uint32_t n = gemv_env_u32("GAUDI_Q8_N", 4096);
    f.warm           = gemv_env_u32("GAUDI_SPMU_WARMUP", 3);
    f.splitk         = shipped_splitk ? 4u : gemv_env_u32("GAUDI_Q8_SPLITK", 0);
    if (k == 0 || n == 0 || k % 32 != 0 || n % 256 != 0) {
        printf("[%s FAIL] bad q8 shape (K %u must be %%32, N %u must be %%256)\n", tag, k, n);
        return false;
    }
    if (f.splitk == 1) {
        printf("[%s FAIL] there is no splitk1 kernel; GAUDI_Q8_SPLITK=0 is the shipped body\n", tag);
        return false;
    }
    const uint32_t nb = k / 32;
    f.k  = k;
    f.n  = n;
    f.nb = nb;

    // a single-TPC launch is the only attributable form (see
    // spmu_gemv_fixture_open): the counter is dcore0/TPC0's EML.
    f.parts = 1;
    f.mask  = 0x1;
    f.dcore = 0;
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);

    f.fd = open_device_retry();
    if (f.fd < 0) {
        printf("[%s FAIL] open\n", tag);
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // same direct-CS path rung_q8_perf uses
    setenv("GGML_GAUDI_BATCH", "0", 1);   // rungs measure single launches
    hlthunk_session & s = gaudi_session_for_fd(f.fd);
    if (!s.ok()) {
        printf("[%s FAIL] session attach\n", tag);
        spmu_q8_fixture_close(f);
        return false;
    }

    f.xq_bytes = k;
    f.xd_bytes = (uint64_t) nb * 4;
    f.wq_bytes = (uint64_t) n * k;
    f.wd_bytes = (uint64_t) n * nb * 2;
    f.o_bytes  = (uint64_t) n * 4 * (f.splitk != 0 ? f.splitk : 1);
    f.x_bytes  = f.xq_bytes + f.xd_bytes;
    uint64_t xq_va = 0, xd_va = 0, wq_va = 0, wd_va = 0, o_va = 0;
    {
        const uint64_t sizes[5] = { f.xq_bytes, f.xd_bytes, f.wq_bytes, f.wd_bytes, f.o_bytes };
        uint64_t *     vas[5]   = { &xq_va, &xd_va, &wq_va, &wd_va, &o_va };
        for (int i = 0; i < 5; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(f.fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(f.fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[%s FAIL] DRAM alloc %d\n", tag, i);
                spmu_q8_fixture_close(f);
                return false;
            }
        }  // handles leak with the process (bring-up rung)
    }

    std::vector<int8_t>   xq(k);
    std::vector<float>    xd(nb);
    std::vector<int8_t>   wq((size_t) n * k);
    std::vector<uint16_t> wd((size_t) n * nb);
    std::vector<float>    out((size_t) n * (f.splitk != 0 ? f.splitk : 1), -1.0f);
    // rung_q8_perf's fill, verbatim: realistic magnitudes (32 chained products
    // wrap an int16 accumulator, and a 1x1 fixture hid the wrap) and the
    // row-interleaved weight plane (the inverse of the shipped x2 MAC map;
    // h98 repaired it from the stale single-operand mac.i8 inverse).
    for (uint32_t kk = 0; kk < k; kk++) {
        xq[kk] = (int8_t) (((kk * 7 + 11) % 61) - 30);
    }
    for (uint32_t b = 0; b < nb; b++) {
        xd[b] = 0.5f + (float) (b % 5) * 0.25f;
    }
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t blk = r / 256, loc = r % 256;
        const uint32_t row = blk * 256 + (loc >> 2) + 64 * (loc & 3);
        for (uint32_t kk = 0; kk < k; kk++) {
            wq[(size_t) kk * n + r] = (int8_t) ((row * 3 + kk * 5) & 0x7f);
        }
        for (uint32_t b = 0; b < nb; b++) {
            wd[(size_t) b * n + row] =
                ggml_fp32_to_fp16(0.25f + (float) ((row * 13 + b * 7) % 9) * 0.125f);
        }
    }
    if (!(s.copy_h2d_direct(xq_va, xq.data(), f.xq_bytes) &&
          s.copy_h2d_direct(xd_va, xd.data(), f.xd_bytes) &&
          s.copy_h2d_direct(wq_va, wq.data(), f.wq_bytes) &&
          s.copy_h2d_direct(wd_va, wd.data(), f.wd_bytes) &&
          s.copy_h2d_direct(o_va, out.data(), f.o_bytes))) {
        printf("[%s FAIL] staging\n", tag);
        spmu_q8_fixture_close(f);
        return false;
    }

    f.l = create_hlthunk_launcher(f.fd);
    if (f.l == nullptr) {
        printf("[%s FAIL] launcher\n", tag);
        spmu_q8_fixture_close(f);
        return false;
    }
    char kb[40];
    // 2026-11-09: the K2 unroll sweep re-run. GAUDI_SPMU_Q8_KERNEL points this
    // fixture at a split-1 probe body (ggml_gemv_q8_0_k2_u{1,2,4,8,16}); the
    // k2 bodies take the same planes and descriptor as the lanes body and are
    // bit-identical in arithmetic. Only legal on the split-1 path.
    const char * q8name = getenv("GAUDI_SPMU_Q8_KERNEL");
    if (q8name != nullptr && q8name[0] != '\0') {
        // PB_SPLIT1 is the registry's statement that this knob selects split-1
        // bodies. The guard reads the attribute, so the classification is the
        // table's, not a second hand-written rule.
        if ((shipped_splitk || f.splitk != 0) &&
            probe_knob_has_flag("GAUDI_SPMU_Q8_KERNEL", PB_SPLIT1)) {
            printf("[%s FAIL] GAUDI_SPMU_Q8_KERNEL is a split-1-only knob (shipped_splitk=%d splitk=%u)\n",
                   tag, (int) shipped_splitk, f.splitk);
            return false;
        }
        f.kname = q8name;
    } else if (shipped_splitk) {
        f.kname = probe_body_by_alias(PF_SPMU_Q8, "splitk4")->kernel;
    } else if (f.splitk != 0) {
        snprintf(kb, sizeof(kb), "ggml_gemv_q8_0_splitk%u", f.splitk);
        f.kname = kb;
    } else {
        f.kname = probe_body_default(PF_SPMU_Q8);
    }
    f.d = {};
    f.d.kernel_name    = f.kname.c_str();
    // split-K multiplies the item count: (N/256) row blocks x S slices
    f.d.index_space[0] = ((n + 255) / 256) * (f.splitk != 0 ? f.splitk : 1);
    f.d.index_space[1] = 1;  // an unset dim1 empties the column loop (K16)
    // h155/W-B: the `_bc` body reads x_q through a 4-byte-element i32 view
    // {K/4, n} (one packed load feeds four broadcasts); every other q8 body
    // takes one byte per element. The raw bytes and the spot-check below are
    // unchanged -- the arithmetic is identical.
    const bool q8_bc = f.kname.size() > 3 &&
                       f.kname.compare(f.kname.size() - 3, 3, "_bc") == 0;
    if (q8_bc) {
        f.d.tensors[0] = { xq_va, { k / 4, 1, 0, 0, 0 }, 4, {} };
    } else {
        f.d.tensors[0] = { xq_va, { k, 1, 0, 0, 0 }, 1, {} };
    }
    f.d.tensors[1]     = { xd_va, { nb, 1, 0, 0, 0 }, 4, {} };
    f.d.tensors[2]     = { wq_va, { n * k, 0, 0, 0, 0 }, 1, {} };  // flat bytes
    f.d.tensors[3]     = { wd_va, { n, nb, 0, 0, 0 }, 2, {} };
    f.d.tensors[4]     = { o_va, { n, f.splitk != 0 ? f.splitk : 1, 0, 0, 0 }, 4, {} };
    f.d.n_inputs       = 4;
    f.d.n_outputs      = 1;

    if (f.l->launch(f.d) != 0 || !s.copy_d2h_direct(out.data(), o_va, f.o_bytes)) {
        printf("[%s FAIL] launch/readback\n", tag);
        spmu_q8_fixture_close(f);
        return false;
    }
    {  // rung_q8_perf's first-rows spot-check (split-K partials summed here).
       // h94 added the GAUDI_Q8_NOSCHECK escape when the reference still carried
       // the old mac.i8 row map; h98 repaired the fill to the shipped x2
       // inverse, so the reference now matches the lanes body. The escape stays
       // as a perf-only convention (label it; never claim numerics from an arm
       // that used it) -- the traffic argument does not depend on the values.
        const bool     noscheck     = gemv_env_u32("GAUDI_Q8_NOSCHECK", 0) != 0;
        uint32_t       bad          = 0;
        const uint32_t rows_checked = n < 8 ? n : 8;
        for (uint32_t row = 0; !noscheck && row < rows_checked; row++) {
            double want = 0;
            for (uint32_t kk = 0; kk < k; kk++) {
                const uint32_t blk = kk / 32;
                want += (double) xq[kk] * xd[blk] * ((row * 3 + kk * 5) & 0x7f) *
                        ggml_fp16_to_fp32(wd[(size_t) blk * n + row]);
            }
            float got_row = out[row];
            if (f.splitk != 0) {
                got_row = 0.0f;
                for (uint32_t sl = 0; sl < f.splitk; sl++) {
                    got_row += out[(size_t) sl * n + row];
                }
            }
            if (fabs(got_row - want) > 1e-3 * fabs(want) + 1e-2) {
                printf("[%s q8] row %u: got %g want %g\n", tag, row, got_row, want);
                bad++;
            }
        }
        printf("[%s q8 %s] spot-check (%s)\n", tag, bad == 0 ? "PASS" : "FAIL",
               noscheck ? "skipped by GAUDI_Q8_NOSCHECK" : "first rows checked");
        if (bad != 0) {
            spmu_q8_fixture_close(f);
            return false;
        }
    }

    printf("[%s] q8 stimulus: kernel=%s K=%u N=%u splitk=%u parts=%u mask=0x%x (dcore %u)"
           " warmup %u (GAUDI_SPMU_WARMUP)\n",
           tag, f.kname.c_str(), k, n, f.splitk, f.parts, f.mask, f.dcore, f.warm);
    return true;
}

static bool spmu_q8_fixture_run(spmu_q8_fixture & f, uint32_t n, const char * tag, double * med,
                                double * lo, double * hi) {
    if (n == 0) {
        return true;
    }
    std::vector<double> us(n);
    for (uint32_t i = 0; i < n; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = f.l->launch(f.d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[%s FAIL] launch %u\n", tag, i);
            return false;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    if (med != nullptr) {
        *med = us[us.size() / 2];
    }
    if (lo != nullptr) {
        *lo = us.front();
    }
    if (hi != nullptr) {
        *hi = us.back();
    }
    return true;
}

// h111: the q6_K body pair -- the clean same-source A/B for the event-22 slack
// hypothesis. `gemv_q6_k_lanes` (71 hot-loop words / 15 empty) and
// `gemv_q6_k_lanes_hoist` (58 / 8) do the same arithmetic over the same bytes
// on two schedules (h79/h105 measured 133.89 vs 133.30 us), so if e22 counts
// empty slots then e22(hoist)/e22(lanes) should track 8/15 = 0.53, while a
// body-class fingerprint gives ~1.0.
//
// GAUDI_SPMU_Q6K_BODY = lanes | hoist (default lanes) selects the ELF by name;
// the stimulus line prints the name it launched, so an A/A (one body twice) is
// visible rather than plausible.
//
// The planes are the q8 fixture's -- gemv_q6_k_lanes_gaudi2.c documents that
// the x2 lane map is Q8_0's and only the scale block differs: w_d is per 16
// elements (K/16), not per 32, because the host repack folds d * sub-scale into
// the f16 plane. The activation side stays {K/32} (the x_d block), which is
// what the kernel reads for its b loop count.
struct spmu_q6k_fixture {
    int               fd = -1;
    launcher *        l  = nullptr;
    gaudi_launch_desc d  = {};
    std::string       kname;
    uint64_t          xq_bytes = 0;
    uint64_t          xd_bytes = 0;
    uint64_t          wq_bytes = 0;
    uint64_t          wd_bytes = 0;
    uint64_t          o_bytes  = 0;
    uint32_t          k     = 0;
    uint32_t          n     = 0;
    uint32_t          nb    = 0;  // K/32: activation scale blocks (x_d dim0)
    uint32_t          sb    = 0;  // K/16: weight scale sub-blocks (w_d dim1)
    uint32_t          parts = 1;
    uint32_t          mask  = 0x1;
    uint32_t          dcore = 0;
    uint32_t          warm  = 0;
};

static void spmu_q6k_fixture_close(spmu_q6k_fixture & f) {
    delete f.l;
    f.l = nullptr;
    if (f.fd >= 0) {
        hlthunk_close(f.fd);
        f.fd = -1;
    }
}

static bool spmu_q6k_fixture_open(spmu_q6k_fixture & f, const char * tag) {
    const uint32_t k = gemv_env_u32("GAUDI_Q6K_K", 14336);
    const uint32_t n = gemv_env_u32("GAUDI_Q6K_N", 4096);
    f.warm           = gemv_env_u32("GAUDI_SPMU_WARMUP", 3);
    if (k == 0 || n == 0 || k % 32 != 0 || n % 256 != 0) {
        printf("[%s FAIL] bad q6k shape (K %u must be %%32, N %u must be %%256)\n", tag, k, n);
        return false;
    }
    const uint32_t nb = k / 32;
    const uint32_t sb = k / 16;
    f.k  = k;
    f.n  = n;
    f.nb = nb;
    f.sb = sb;

    // a single-TPC launch is the only attributable form (see
    // spmu_q8_fixture_open): the counter is dcore0/TPC0's EML.
    f.parts = 1;
    f.mask  = 0x1;
    f.dcore = 0;
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);

    f.fd = open_device_retry();
    if (f.fd < 0) {
        printf("[%s FAIL] open\n", tag);
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    hlthunk_session & s = gaudi_session_for_fd(f.fd);
    if (!s.ok()) {
        printf("[%s FAIL] session attach\n", tag);
        spmu_q6k_fixture_close(f);
        return false;
    }

    f.xq_bytes = k;
    f.xd_bytes = (uint64_t) nb * 4;
    f.wq_bytes = (uint64_t) n * k;
    f.wd_bytes = (uint64_t) n * sb * 2;
    f.o_bytes  = (uint64_t) n * 4;
    uint64_t xq_va = 0, xd_va = 0, wq_va = 0, wd_va = 0, o_va = 0;
    {
        const uint64_t sizes[5] = { f.xq_bytes, f.xd_bytes, f.wq_bytes, f.wd_bytes, f.o_bytes };
        uint64_t *     vas[5]   = { &xq_va, &xd_va, &wq_va, &wd_va, &o_va };
        for (int i = 0; i < 5; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(f.fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(f.fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[%s FAIL] DRAM alloc %d\n", tag, i);
                spmu_q6k_fixture_close(f);
                return false;
            }
        }
    }

    std::vector<int8_t>   xq(k);
    std::vector<float>    xd(nb);
    std::vector<int8_t>   wq((size_t) n * k);
    std::vector<uint16_t> wd((size_t) n * sb);
    std::vector<float>    out((size_t) n, -1.0f);
    // Same magnitude discipline as the q8 fixture. Activation codes stay in
    // [-30, 30] (|q| <= 63); weight codes are the raw 6-bit form 0..63, which
    // the kernel's MAC turns into (q - 32) in [-32, 31]. w_d holds d*scale and
    // must be finite/small; its dim1 is K/16, so index sb_i * n + row.
    for (uint32_t kk = 0; kk < k; kk++) {
        xq[kk] = (int8_t) (((kk * 7 + 11) % 61) - 30);
    }
    for (uint32_t b = 0; b < nb; b++) {
        xd[b] = 0.5f + (float) (b % 5) * 0.25f;
    }
    for (uint32_t r = 0; r < n; r++) {
        for (uint32_t kk = 0; kk < k; kk++) {
            wq[(size_t) kk * n + r] = (int8_t) ((r * 3 + kk * 5) & 63);
        }
        for (uint32_t bi = 0; bi < sb; bi++) {
            wd[(size_t) bi * n + r] = ggml_fp32_to_fp16(0.25f + (float) ((r * 13 + bi * 7) % 9) * 0.125f);
        }
    }
    if (!(s.copy_h2d_direct(xq_va, xq.data(), f.xq_bytes) &&
          s.copy_h2d_direct(xd_va, xd.data(), f.xd_bytes) &&
          s.copy_h2d_direct(wq_va, wq.data(), f.wq_bytes) &&
          s.copy_h2d_direct(wd_va, wd.data(), f.wd_bytes) &&
          s.copy_h2d_direct(o_va, out.data(), f.o_bytes))) {
        printf("[%s FAIL] staging\n", tag);
        spmu_q6k_fixture_close(f);
        return false;
    }

    f.l = create_hlthunk_launcher(f.fd);
    if (f.l == nullptr) {
        printf("[%s FAIL] launcher\n", tag);
        spmu_q6k_fixture_close(f);
        return false;
    }
    const char * body = getenv("GAUDI_SPMU_Q6K_BODY");
    const char * body_alias = (body != nullptr && body[0] != '\0') ? body : "lanes";
    const probe_body_row * brow = probe_body_by_alias(PF_SPMU_Q6K, body_alias);
    if (brow == nullptr) {
        printf("[%s FAIL] unknown GAUDI_SPMU_Q6K_BODY '%s' (lanes | hoist)\n", tag, body);
        spmu_q6k_fixture_close(f);
        return false;
    }
    f.kname = brow->kernel;

    f.d = {};
    f.d.kernel_name    = f.kname.c_str();
    f.d.index_space[0] = (n + 255) / 256;
    f.d.index_space[1] = 1;  // an unset dim1 empties the column loop (K16)
    f.d.tensors[0]     = { xq_va, { k, 1, 0, 0, 0 }, 1, {} };
    f.d.tensors[1]     = { xd_va, { nb, 1, 0, 0, 0 }, 4, {} };
    f.d.tensors[2]     = { wq_va, { n * k, 0, 0, 0, 0 }, 1, {} };  // flat bytes
    f.d.tensors[3]     = { wd_va, { n, sb, 0, 0, 0 }, 2, {} };
    f.d.tensors[4]     = { o_va, { n, 1, 0, 0, 0 }, 4, {} };
    f.d.n_inputs       = 4;
    f.d.n_outputs      = 1;

    if (f.l->launch(f.d) != 0 || !s.copy_d2h_direct(out.data(), o_va, f.o_bytes)) {
        printf("[%s FAIL] launch/readback\n", tag);
        spmu_q6k_fixture_close(f);
        return false;
    }
    {  // delivery/sanity only -- rung_q6k* owns numerics; SPMU needs the body
       // to run, not to be exact.
        double acc = 0.0;
        bool   bad = false;
        for (size_t i = 0; i < out.size(); i++) {
            if (!std::isfinite(out[i])) {
                bad = true;
                break;
            }
            acc += fabs(out[i]);
        }
        printf("[%s q6k %s] sanity (finite, mean |out| %.4f)\n", tag, (!bad && acc > 0.0) ? "PASS" : "FAIL",
               acc / (double) out.size());
        if (bad || acc == 0.0) {
            spmu_q6k_fixture_close(f);
            return false;
        }
    }

    printf("[%s] q6k stimulus: kernel=%s K=%u N=%u parts=%u mask=0x%x (dcore %u) warmup %u\n",
           tag, f.kname.c_str(), k, n, f.parts, f.mask, f.dcore, f.warm);
    return true;
}

static bool spmu_q6k_fixture_run(spmu_q6k_fixture & f, uint32_t n, const char * tag, double * med,
                                 double * lo, double * hi) {
    if (n == 0) {
        return true;
    }
    std::vector<double> us(n);
    for (uint32_t i = 0; i < n; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = f.l->launch(f.d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[%s FAIL] launch %u\n", tag, i);
            return false;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    if (med != nullptr) {
        *med = us[us.size() / 2];
    }
    if (lo != nullptr) {
        *lo = us.front();
    }
    if (hi != nullptr) {
        *hi = us.back();
    }
    return true;
}

// T21: the mxfp4 decode stimulus -- the static table's most VPU-bound body
// (mxfp4/iq4_xs lanes: VPU 131 of 144 words, 91 % occupancy). Same shape,
// plane structure and row interleave as the q8 fixture (the kernels share the
// x2 MAC map; gemv_mxfp4_lanes_gaudi2.c documents the planes). Differences:
// the code plane is packed E2M1 nibbles (low = element k0+j, high = k0+j+16),
// the decode runs through the 256-byte LUT (E2M1 doubled kvalues x16), and
// both scale planes are f32 (x_d per 32-block, w_d = 2^(e-128) per row/block).
// h141-era: the three decode lanes bodies that had no runtime fingerprint
// (the h108 join covered q8_0/q8s/mx/fa only). One fixture, three bodies
// selected by GAUDI_SPMU_Q4X_BODY: `q4_0` (ggml_gemv_q4_0_lanes, the sub-8
// nibble body), `q4_k` (ggml_gemv_q4_k_lanes, affine nibble), `q5_k`
// (ggml_gemv_q5_k_lanes, one byte per 5-bit code). Plane layouts are the
// kernel headers' contracts verbatim; the row interleave is the mx/q8 x2 map.
struct spmu_q4x_fixture {
    int               fd   = -1;
    launcher *        l    = nullptr;
    gaudi_launch_desc d    = {};
    std::string       kname;
    std::string       kname_override;  // set by a body alias (q4_0_zp)
    int               kind = 0;  // 0 = q4_0, 1 = q4_K, 2 = q5_K
    uint32_t          k    = 0;
    uint32_t          n    = 0;
    uint32_t          nb   = 0;
    uint32_t          parts = 1;
    uint32_t          mask  = 0x1;
    uint32_t          dcore = 0;
    uint32_t          warm  = 0;
};

static void spmu_q4x_fixture_close(spmu_q4x_fixture & f) {
    delete f.l;
    f.l = nullptr;
    if (f.fd >= 0) {
        hlthunk_close(f.fd);
        f.fd = -1;
    }
}

static bool spmu_q4x_fixture_open(spmu_q4x_fixture & f, const char * tag) {
    const char *   body = getenv("GAUDI_SPMU_Q4X_BODY");
    const char *   body_alias = (body != nullptr && body[0] != '\0') ? body : "q4_0";
    const probe_body_row * brow = probe_body_by_alias(PF_SPMU_Q4X, body_alias);
    if (brow == nullptr) {
        printf("[%s FAIL] unknown GAUDI_SPMU_Q4X_BODY '%s' (q4_0 | q4_0_zp | q4_k | q5_k | q4_k_u4cvt{,_base,_epix2} | q4_k_epix2)\n", tag, body);
        return false;
    }
    f.kind = brow->kind;
    if ((brow->flags & PB_NAMED_KERNEL) != 0) {
        // q4_0_zp pins its own kernel name: the SHIPPED decode default; bare
        // q4_0 is the legacy sub-form control. Same planes, same descriptor,
        // same reference (the zp is the MAC's -8 immediate; the arithmetic is
        // identical).
        f.kname_override = brow->kernel;
    }
    // h223: the 128-row-block / 512-row-item body lives on a different weight
    // plane (4 consecutive k per chunk, [bi][cc][256 B]) and a packed activation
    // plane; the registry marks that kernel variant PB_BLK128, like the h204
    // acc16 arm below.
    const char * const q4x_kernel_early = getenv("GAUDI_SPMU_Q4X_KERNEL");
    const probe_body_row * krow_early =
        q4x_kernel_early != nullptr ? probe_body_by_kernel(q4x_kernel_early) : nullptr;
    const bool blk128 = krow_early != nullptr && (krow_early->flags & PB_BLK128) != 0;
    if (blk128 && f.kind != 0) {
        printf("[%s FAIL] blk128 is q4_0-family only (kind %d)\n", tag, f.kind);
        return false;
    }
    const uint32_t k = gemv_env_u32("GAUDI_Q4X_K", 14336);
    const uint32_t n = gemv_env_u32("GAUDI_Q4X_N", 4096);
    f.warm           = gemv_env_u32("GAUDI_SPMU_WARMUP", 3);
    if (k == 0 || n == 0 || k % 32 != 0 || n % 256 != 0 || (blk128 && n % 512 != 0)) {
        printf("[%s FAIL] bad q4x shape (K %u must be %%32, N %u must be %%256%s)\n", tag, k, n,
               blk128 ? " and %%512" : "");
        return false;
    }
    const uint32_t nb = k / 32;
    f.k = k;
    f.n = n;
    f.nb = nb;

    // single-TPC launch: the counter is dcore0/TPC0's EML (see spmu_q8_fixture_open)
    f.parts = 1;
    f.mask  = 0x1;
    f.dcore = 0;
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);

    f.fd = open_device_retry();
    if (f.fd < 0) {
        printf("[%s FAIL] open\n", tag);
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    hlthunk_session & s = gaudi_session_for_fd(f.fd);
    if (!s.ok()) {
        printf("[%s FAIL] session attach\n", tag);
        spmu_q4x_fixture_close(f);
        return false;
    }

    const bool     affine  = f.kind != 0;              // q4_K / q5_K carry x_s + w_m
    const bool     bytewise = f.kind == 2;             // q5_K: one byte per element
    const uint64_t xq_bytes = blk128 ? (uint64_t) nb * 1024 : k;  // packed: 4 x 256 B per 32-k block
    const uint64_t xd_bytes = (uint64_t) nb * 4;       // f32 per 32-block
    const uint64_t xs_bytes = affine ? (uint64_t) nb * 4 : 0;
    const uint64_t wq_bytes = (uint64_t) (bytewise ? k : k / 2) * n;
    const uint64_t wd_bytes = (uint64_t) n * nb * 2;   // f16 per (row, block)
    const uint64_t wm_bytes = affine ? (uint64_t) n * nb * 2 : 0;
    const uint64_t o_bytes  = (uint64_t) n * 4;
    uint64_t xq_va = 0, xd_va = 0, xs_va = 0, wq_va = 0, wd_va = 0, wm_va = 0, o_va = 0;
    {
        const uint64_t sizes[7] = { xq_bytes, xd_bytes, xs_bytes, wq_bytes, wd_bytes, wm_bytes, o_bytes };
        uint64_t *     vas[7]   = { &xq_va, &xd_va, &xs_va, &wq_va, &wd_va, &wm_va, &o_va };
        for (int i = 0; i < 7; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            const uint64_t h = hlthunk_device_memory_alloc(f.fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(f.fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[%s FAIL] DRAM alloc %d\n", tag, i);
                spmu_q4x_fixture_close(f);
                return false;
            }
        }  // handles leak with the process (bring-up rung)
    }

    std::vector<int8_t>    act(k);                     // logical activation (reference)
    std::vector<int8_t>    xq((size_t) xq_bytes);      // upload plane (packed for blk128)
    std::vector<float>     xd(nb);
    std::vector<float>     xs(affine ? nb : 0, 0.0f);
    std::vector<uint8_t>   wq((size_t) wq_bytes);
    std::vector<uint16_t>  wd((size_t) n * nb);
    std::vector<uint16_t>  wm(affine ? (size_t) n * nb : 0);
    std::vector<float>     out(n, -1.0f);
    for (uint32_t kk = 0; kk < k; kk++) {
        act[kk] = (int8_t) (((kk * 7 + 11) % 61) - 30);
    }
    if (blk128) {
        // packed plane: per 32-k block 4 x 256 B, byte l of vector j holds
        // act[8j + (l&7)] (each k replicated 32x within a 256-B vector).
        for (uint32_t jj = 0; jj < nb * 4; jj++) {
            for (uint32_t l = 0; l < 256; l++) {
                xq[(size_t) jj * 256 + l] = act[8 * jj + (l & 7)];
            }
        }
    } else {
        for (uint32_t kk = 0; kk < k; kk++) {
            xq[kk] = act[kk];
        }
    }
    for (uint32_t b = 0; b < nb; b++) {
        xd[b] = 0.5f + (float) (b % 5) * 0.25f;
        if (affine) {  // the quantized block SUM, exact against the MAC operand
            int sum = 0;
            for (uint32_t j = 0; j < 32; j++) {
                sum += act[b * 32 + j];
            }
            xs[b] = (float) sum;
        }
    }
    // code(k, row): q4_0's weight is code-8; q4_K/q5_K use the raw code
    // (affine d*sc*q - dmin*m). Same LCG family as the mx fixture.
    const int      cw   = f.kind == 2 ? 31 : 15;
    // h204: the acc16 x2 MAC's operand map is lane = 128*(p&1) + (p>>1) over
    // the 256-byte operand (measured on silicon, h4-notes §11), unlike the
    // int32 x2 form's 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1). The repack (this
    // loop) carries the map, so it is selected by the kernel under test; the
    // shipped arms keep the int32 map byte-identically.
    const char * const q4x_kernel = getenv("GAUDI_SPMU_Q4X_KERNEL");
    const char * const row_map    = getenv("GAUDI_Q4X_ROW_MAP");
    const probe_body_row * krow =
        q4x_kernel != nullptr ? probe_body_by_kernel(q4x_kernel) : nullptr;
    const bool         acc16_map  =
        (krow != nullptr && (krow->flags & PB_ACC16) != 0) ||
        (row_map != nullptr && strcmp(row_map, "acc16") == 0);
    if (blk128) {
        // 4 CONSECUTIVE k per chunk: per (512-row item, 32-k block) 8192 B =
        // [bi][cc][256 B]; position 2rr = row (128*bi+rr) byte 2cc, position
        // 2rr+1 = byte 2cc+1 (k 4cc..4cc+3). The permutation lives entirely in
        // this plane: d and the output stay in natural row order, and the body's
        // fold (lane rr + lane 128+rr) sums all four k of row r.
        for (uint32_t r = 0; r < n; r++) {
            const uint32_t item = r / 512, loc = r % 512;
            const uint32_t bi = loc / 128, rr = loc % 128;
            for (uint32_t b = 0; b < nb; b++) {
                const uint32_t k0 = b * 32;
                const size_t   base = (size_t) item * (nb * 8192) + (size_t) b * 8192 + (size_t) bi * 2048;
                for (uint32_t cc = 0; cc < 8; cc++) {
                    const uint32_t e  = k0 + 4 * cc;
                    const uint8_t  c0 = (uint8_t) ((r * 3 + (e + 0) * 5) & cw);
                    const uint8_t  c1 = (uint8_t) ((r * 3 + (e + 1) * 5) & cw);
                    const uint8_t  c2 = (uint8_t) ((r * 3 + (e + 2) * 5) & cw);
                    const uint8_t  c3 = (uint8_t) ((r * 3 + (e + 3) * 5) & cw);
                    const size_t   off = base + (size_t) cc * 256 + 2 * rr;
                    wq[off]     = (uint8_t) (c0 | (c1 << 4));
                    wq[off + 1] = (uint8_t) (c2 | (c3 << 4));
                }
                wd[(size_t) b * n + r] = ggml_fp32_to_fp16(0.25f + (float) ((r * 13 + b * 7) % 9) * 0.125f);
            }
        }
    } else
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t blk = r / 256, loc = r % 256;
        const uint32_t row = acc16_map
            ? blk * 256 + (loc >> 1) + 128 * (loc & 1)   // acc16 operand map
            : blk * 256 + (loc >> 2) + 64 * (loc & 3);   // int32 x2 map (shipped)
        for (uint32_t b = 0; b < nb; b++) {
            const uint32_t k0 = b * 32, m0 = b * 16;
            if (bytewise) {  // q5_K: one code byte per element
                for (uint32_t j = 0; j < 32; j++) {
                    wq[(size_t) (k0 + j) * n + r] = (uint8_t) ((row * 3 + (k0 + j) * 5) & cw);
                }
            } else {  // nibble byte j: element k0+j LOW, k0+j+16 HIGH
                for (uint32_t j = 0; j < 16; j++) {
                    const uint8_t lo = (uint8_t) ((row * 3 + (k0 + j) * 5) & cw);
                    const uint8_t hi = (uint8_t) ((row * 3 + (k0 + j + 16) * 5) & cw);
                    wq[(size_t) (m0 + j) * n + r] = (uint8_t) (lo | (hi << 4));
                }
            }
            wd[(size_t) b * n + row] = ggml_fp32_to_fp16(0.25f + (float) ((row * 13 + b * 7) % 9) * 0.125f);
            if (affine) {
                wm[(size_t) b * n + row] = ggml_fp32_to_fp16(0.125f + (float) ((row * 5 + b * 3) % 7) * 0.0625f);
            }
        }
    }
    if (!(s.copy_h2d_direct(xq_va, xq.data(), xq_bytes) &&
          s.copy_h2d_direct(xd_va, xd.data(), xd_bytes) &&
          (!affine || s.copy_h2d_direct(xs_va, xs.data(), xs_bytes)) &&
          s.copy_h2d_direct(wq_va, wq.data(), wq_bytes) &&
          s.copy_h2d_direct(wd_va, wd.data(), wd_bytes) &&
          (!affine || s.copy_h2d_direct(wm_va, wm.data(), wm_bytes)) &&
          s.copy_h2d_direct(o_va, out.data(), o_bytes))) {
        printf("[%s FAIL] staging\n", tag);
        spmu_q4x_fixture_close(f);
        return false;
    }

    f.l = create_hlthunk_launcher(f.fd);
    if (f.l == nullptr) {
        printf("[%s FAIL] launcher\n", tag);
        spmu_q4x_fixture_close(f);
        return false;
    }
    // 2026-11-11: raw-name override for the q4_0-family ablation probes (the
    // q4_0 planes/descriptor; refuses the affine bodies whose signatures differ)
    {
        const char * v = getenv("GAUDI_SPMU_Q4X_KERNEL");
        if (v != nullptr && v[0] != '\0') {
            if (f.kind != 0) {
                printf("[%s FAIL] GAUDI_SPMU_Q4X_KERNEL is q4_0-family only (kind %d)\n", tag, f.kind);
                spmu_q4x_fixture_close(f);
                return false;
            }
            f.kname_override = v;
        }
    }
    f.kname = f.kname_override.empty() ? probe_q4x_default_kernel(f.kind) : f.kname_override;

    f.d = {};
    f.d.kernel_name   = f.kname.c_str();
    f.d.index_space[0] = blk128 ? (n + 511) / 512 : (n + 255) / 256;
    f.d.index_space[1] = 1;  // an unset dim1 empties the column loop (K16)
    f.d.tensors[0]     = { xq_va, { blk128 ? (uint32_t) ((uint64_t) nb * 1024) : k, 1, 0, 0, 0 }, 1, {} };
    f.d.tensors[1]     = { xd_va, { nb, 1, 0, 0, 0 }, 4, {} };
    uint32_t           ti = 2;
    if (affine) {
        f.d.tensors[ti++] = { xs_va, { nb, 1, 0, 0, 0 }, 4, {} };
    }
    f.d.tensors[ti++] = { wq_va, { (uint32_t) wq_bytes, 0, 0, 0, 0 }, 1, {} };  // flat bytes
    f.d.tensors[ti++] = { wd_va, { n, nb, 0, 0, 0 }, 2, {} };
    if (affine) {
        f.d.tensors[ti++] = { wm_va, { n, nb, 0, 0, 0 }, 2, {} };
    }
    f.d.tensors[ti++] = { o_va, { n, 1, 0, 0, 0 }, 4, {} };
    f.d.n_inputs      = ti - 1;
    f.d.n_outputs     = 1;

    if (f.l->launch(f.d) != 0 || !s.copy_d2h_direct(out.data(), o_va, o_bytes)) {
        printf("[%s FAIL] launch/readback\n", tag);
        spmu_q4x_fixture_close(f);
        return false;
    }
    {  // first-rows spot-check, double reference (the mx fixture's form)
        uint32_t       bad          = 0;
        const uint32_t rows_checked = n < 8 ? n : 8;
        for (uint32_t row = 0; row < rows_checked; row++) {
            double want = 0;
            for (uint32_t b = 0; b < nb; b++) {
                double blk_sum = 0;
                for (uint32_t j = 0; j < 32; j++) {
                    const uint32_t kk = b * 32 + j;
                    const int      code = (row * 3 + kk * 5) & cw;
                    blk_sum += (double) act[kk] * (f.kind == 0 ? (code - 8) : code);
                }
                const float wdv = ggml_fp16_to_fp32(wd[(size_t) b * n + row]);
                if (affine) {
                    const float wmv = ggml_fp16_to_fp32(wm[(size_t) b * n + row]);
                    want += (double) xd[b] * (wdv * blk_sum - wmv * xs[b]);
                } else {
                    want += (double) xd[b] * wdv * blk_sum;
                }
            }
            if (fabs(out[row] - want) > 1e-3 * fabs(want) + 1e-2) {
                if (bad < 4) {
                    printf("[%s q4x spot FAIL] row %u out %f want %f\n", tag, row, out[row], want);
                }
                bad++;
            }
        }
        printf("[%s q4x %s] spot-check %s (%u bad of %u)\n", tag, f.kname.c_str(),
               bad == 0 ? "PASS" : "FAIL", bad, rows_checked);
        // 2026-11-11: the ablation arms are wrong-arithmetic BY DESIGN; the
        // escape is explicit so a real body can never hide behind it.
        if (bad != 0 && gemv_env_u32("GAUDI_Q4X_NOSCHECK", 0) != 0) {
            printf("[%s q4x] spot-check skipped by GAUDI_Q4X_NOSCHECK (ablation arm)\n", tag);
            bad = 0;
        }
        if (bad != 0) {
            spmu_q4x_fixture_close(f);
            return false;  // a wrong plane must not become a fingerprint
        }
    }

    printf("[%s] q4x stimulus: kernel=%s K=%u N=%u parts=%u mask=0x%x (dcore %u) warmup %u\n",
           tag, f.kname.c_str(), k, n, f.parts, f.mask, f.dcore, f.warm);
    return true;
}

static bool spmu_q4x_fixture_run(spmu_q4x_fixture & f, uint32_t n, const char * tag, double * med,
                                 double * lo, double * hi) {
    if (n == 0) {
        return true;
    }
    std::vector<double> us(n);
    for (uint32_t i = 0; i < n; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = f.l->launch(f.d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[%s FAIL] launch %u\n", tag, i);
            return false;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    if (med != nullptr) {
        *med = us[us.size() / 2];
    }
    if (lo != nullptr) {
        *lo = us.front();
    }
    if (hi != nullptr) {
        *hi = us.back();
    }
    return true;
}

// ---------------------------------------------------------------------------
// h328 -- the blk128 prefill probe's PER-ROW card diff (m=512 control, m=1024)
//
// h326's CPU emulation is exact at both shapes and the built .tpcasm's
// wbase/row0/scale arithmetic is correct, so the m > 512 card failure lives in
// the emitted code or a stateful resource. This rung stages the probe's exact
// production descriptor (gaudi-ops.cpp q4t_blk128probe):
//     x_q {k/4, n_tok} i32 | x_d {nb, n_tok} f32 | the blk128 weight plane
//     flat | w_d {n_pad, nb} f16 | output {n, n_tok} f32,
//     grid (n_pad/512)*n_tok x 1, one TPC part.
// It launches the probe ELF by name once per shape in ONE process (512 first,
// so a fault at 1024 still leaves the control's rows), prints for every output
// row `row / first_bad_col / got / want` against a double reference, and for
// the first bad row prints the weight-plane bytes and the scale row the body's
// source algebra reads versus the faithful read. It then evaluates six C++
// body models at that row (the h326 emulator's index arithmetic: wbase item
// stride, rb dropped, scale row0, and a stateful half-blend, plus the h223
// lane-parity activation-byte select) so the card value is attributed to a
// model rather than just declared wrong.
//
// Knobs: GAUDI_PERROW_ROWS="512,1024" (default), GAUDI_PERROW_KERNEL (default
// gemv_q4_0_lanes_tok_blk128probe), GAUDI_PERROW_DRY=1 = the C++ body models
// instead of the card (non-vacuity: faithful must be 0 bad rows at both
// shapes; each planted defect must be named). Card-only: the stub has no
// blk128 arithmetic. h328.
// ---------------------------------------------------------------------------
struct h328_case {
    uint32_t k = 256;   // K
    uint32_t nb = 8;    // 32-element blocks
    uint32_t ntok = 4;  // columns
    uint32_t n = 0;     // output rows
    uint32_t n_pad = 0; // 512-row multiple
    std::vector<int8_t>   q;   // q[kk*ntok + c]   (quantized activation)
    std::vector<float>    xd;  // xd[b + c*nb]     (activation scale, the {nb,n_tok} descriptor order)
    std::vector<uint8_t>  wq;  // blk128 plane, n_pad*(k/2) B
    std::vector<uint16_t> wd;  // wd[b*n_pad + row] (f16 weight scale)
};

// A non-periodic 4-bit code: a linear form masked with &15 is invariant under
// the 16-row / 16-k shifts the wbase controls probe (h328's dry run caught a
// 3*512 % 16 == 0 and 5*32 % 16 == 0 fixture that made the wbase defects
// invisible), so mix before masking.
static uint32_t h328_code(uint32_t row, uint32_t kk) {
    uint32_t h = row * 2654435761u + kk * 40503u;
    h ^= h >> 13;
    h *= 2246822519u;
    h ^= h >> 15;
    return h & 15u;
}

static bool h328_close(double got, double want) {
    return std::fabs(got - want) <= 1e-5 * std::fabs(want) + 1e-3;
}

static void h328_stage(h328_case & c, uint32_t rows) {
    c.n     = rows;
    c.n_pad = (rows + 511u) / 512u * 512u;
    const uint32_t k = c.k, nb = c.nb, ntok = c.ntok;
    c.q.assign((size_t) k * ntok, 0);
    for (uint32_t kk = 0; kk < k; ++kk) {
        for (uint32_t cc = 0; cc < ntok; ++cc) {
            c.q[(size_t) kk * ntok + cc] = (int8_t) ((int) ((kk * 7u + cc * 13u + 11u) % 61u) - 30);
        }
    }
    c.xd.assign((size_t) nb * ntok, 0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t cc = 0; cc < ntok; ++cc) {
            // descriptor order {nb, n_tok}: element (b,c) is flat b + c*nb
            c.xd[b + cc * nb] = 0.002f + 0.0003f * (float) ((b * 3u + cc * 5u) % 7u);
        }
    }
    c.wq.assign((size_t) c.n_pad * (k / 2), 0);
    c.wd.assign((size_t) c.n_pad * nb, 0);
    for (uint32_t row = 0; row < c.n; ++row) {
        const uint32_t item = row / 512u, loc = row % 512u, bi = loc / 128u, r = loc % 128u;
        for (uint32_t b = 0; b < nb; ++b) {
            c.wd[(size_t) b * c.n_pad + row] =
                ggml_fp32_to_fp16(0.25f + (float) ((row * 13u + b * 7u) % 9u) * 0.125f);
            const size_t base = (size_t) item * (nb * 8192u) + (size_t) b * 8192u + (size_t) bi * 2048u;
            for (uint32_t cc = 0; cc < 8; ++cc) {
                const uint32_t e   = b * 32u + 4u * cc;
                const size_t   off = base + (size_t) cc * 256u + 2u * r;
                c.wq[off]     = (uint8_t) (h328_code(row, e)     | (h328_code(row, e + 1u) << 4));
                c.wq[off + 1] = (uint8_t) (h328_code(row, e + 2u) | (h328_code(row, e + 3u) << 4));
            }
        }
    }
}

// Double reference: natural row order, exact integer inner sum per 32-k block.
static double h328_ref(const h328_case & c, uint32_t row, uint32_t col) {
    double acc = 0.0;
    for (uint32_t b = 0; b < c.nb; ++b) {
        long s = 0;
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t kk = b * 32u + j;
            s += (long) c.q[(size_t) kk * c.ntok + col] * (long) ((int) h328_code(row, kk) - 8);
        }
        acc += (double) ggml_fp16_to_fp32(c.wd[(size_t) b * c.n_pad + row]) *
               (double) c.xd[b + col * c.nb] * (double) s;
    }
    return acc;
}

// The body's data path in double, with the h326 emulator's planted variants.
//   0 faithful            1 wbase B=1 (item stride)   2 scale row0 dropped
//   3 wbase rb dropped    4 half-blend with item 0     5 shuffle parity l>>7
static std::vector<double> h328_emulate(const h328_case & c, int variant) {
    std::vector<double> out((size_t) c.ntok * c.n, 0.0);  // out[c*n + row]
    const uint32_t      nidx = (c.n_pad / 512u) * c.ntok;
    for (uint32_t idx = 0; idx < nidx; ++idx) {
        const uint32_t rb   = idx / c.ntok;
        const uint32_t col  = idx % c.ntok;
        const uint32_t row0 = rb * 512u;
        const size_t   wbase = variant == 3 ? 0u
                             : (size_t) rb * (variant == 1 ? 1u : c.nb) * 8192u;
        double acc[4][128] = {};
        for (uint32_t b = 0; b < c.nb; ++b) {
            double a1[4][128] = {}, a2[4][128] = {};
            for (uint32_t cc = 0; cc < 8; ++cc) {
                const uint32_t wk = 4u * (b * 8u + cc);
                const int w0 = c.q[(size_t) (wk + 0u) * c.ntok + col];
                const int w1 = c.q[(size_t) (wk + 1u) * c.ntok + col];
                const int w2 = c.q[(size_t) (wk + 2u) * c.ntok + col];
                const int w3 = c.q[(size_t) (wk + 3u) * c.ntok + col];
                const int lo_e = w0, lo_o = variant == 5 ? w0 : w2;
                const int hi_e = w1, hi_o = variant == 5 ? w1 : w3;
                for (uint32_t bi = 0; bi < 4; ++bi) {
                    const size_t off = wbase + (size_t) b * 8192u + (size_t) bi * 2048u +
                                       (size_t) cc * 256u;
                    for (uint32_t r = 0; r < 128; ++r) {
                        const uint8_t be = c.wq[off + 2u * r];
                        const uint8_t bo = c.wq[off + 2u * r + 1u];
                        a1[bi][r] += (double) lo_e * ((be & 15) - 8) + (double) hi_e * ((be >> 4) - 8);
                        a2[bi][r] += (double) lo_o * ((bo & 15) - 8) + (double) hi_o * ((bo >> 4) - 8);
                    }
                }
            }
            const double xs = c.xd[b + col * c.nb];
            for (uint32_t bi = 0; bi < 4; ++bi) {
                const uint32_t srow = (variant == 2 ? 0u : row0) + 128u * bi;
                for (uint32_t r = 0; r < 128; ++r) {
                    // the 128-lane weight-scale load: lane r is w_d row srow+r
                    const double ws = ggml_fp16_to_fp32(c.wd[(size_t) b * c.n_pad + srow + r]);
                    acc[bi][r] += ws * xs * (a1[bi][r] + a2[bi][r]);
                }
            }
        }
        for (uint32_t bi = 0; bi < 4; ++bi) {
            for (uint32_t r = 0; r < 128; ++r) {
                const uint32_t row = row0 + 128u * bi + r;
                if (row < c.n) {
                    out[(size_t) col * c.n + row] = acc[bi][r];
                }
            }
        }
    }
    if (variant == 4) {  // a stateful contamination: half of item 0's row leaks in
        for (uint32_t col = 0; col < c.ntok; ++col) {
            for (uint32_t row = 512; row < c.n; ++row) {
                out[(size_t) col * c.n + row] =
                    0.5 * out[(size_t) col * c.n + row] +
                    0.5 * out[(size_t) col * c.n + row - 512u];
            }
        }
    }
    return out;
}

struct h328_diff {
    uint32_t exact = 0, bad = 0;
    uint32_t first_row = UINT32_MAX, first_col = 0;
    double   first_got = 0.0, first_want = 0.0;
};

static h328_diff h328_report(const h328_case & c, const std::vector<double> & out, const char * tag,
                             bool verbose_rows) {
    h328_diff d;
    std::vector<uint32_t> blk((size_t) ((c.n + 127u) / 128u), 0);
    for (uint32_t row = 0; row < c.n; ++row) {
        uint32_t bc = UINT32_MAX;
        double   bg = 0.0, bw = 0.0, md = 0.0;
        for (uint32_t col = 0; col < c.ntok; ++col) {
            const double want = h328_ref(c, row, col);
            const double got  = out[(size_t) col * c.n + row];
            const double e    = std::fabs(got - want);
            if (e > md) {
                md = e;
            }
            if (bc == UINT32_MAX && !h328_close(got, want)) {
                bc = col;
                bg = got;
                bw = want;
            }
        }
        if (bc == UINT32_MAX) {
            d.exact++;
        } else {
            d.bad++;
            blk[row / 128u]++;
            if (d.first_row == UINT32_MAX) {
                d.first_row  = row;
                d.first_col  = bc;
                d.first_got  = bg;
                d.first_want = bw;
            }
        }
        if (verbose_rows) {
            if (bc == UINT32_MAX) {
                printf("[H328 row] %s row=%u bad=0 col=- maxdiff=%.3e\n", tag, row, md);
            } else {
                printf("[H328 row] %s row=%u bad=1 col=%u got=%.9g want=%.9g maxdiff=%.3e\n", tag, row,
                       bc, bg, bw, md);
            }
        }
    }
    if (d.first_row == UINT32_MAX) {
        printf("[H328 shape] %s rows=%u exact=%u bad=0 first_bad=- col=- got=- want=-\n", tag, c.n,
               d.exact);
    } else {
        printf("[H328 shape] %s rows=%u exact=%u bad=%u first_bad=%u col=%u got=%.9g want=%.9g\n", tag,
               c.n, d.exact, d.bad, d.first_row, d.first_col, d.first_got, d.first_want);
    }
    printf("[H328 blocks] %s bad per 128-row block:", tag);
    for (size_t i = 0; i < blk.size(); ++i) {
        printf(" %zu:%u", i, blk[i]);
    }
    printf("\n");
    return d;
}

static void h328_provenance(const h328_case & c, const std::vector<double> & got, const h328_diff & d) {
    if (d.first_row == UINT32_MAX) {
        printf("[H328 prov] no bad row to explain\n");
        return;
    }
    const uint32_t row = d.first_row, col = d.first_col;
    const double   g    = got[(size_t) col * c.n + row];
    const double   want = h328_ref(c, row, col);
    printf("[H328 prov] first bad row=%u col=%u got=%.9g want=%.9g delta=%.6g\n", row, col, g, want,
           g - want);
    const uint32_t rb = row / 512u, bi = (row % 512u) / 128u, r = row % 128u, row0 = rb * 512u;
    printf("[H328 prov] row maps to item rb=%u bi=%u r=%u; item stride %u B of the plane\n", rb, bi, r,
           c.nb * 8192u);
    for (uint32_t s = 0; s < 3; ++s) {
        const uint32_t b = s == 0 ? 0u : (s == 1 ? 1u : c.nb - 1u);
        const size_t   base = (size_t) rb * c.nb * 8192u + (size_t) b * 8192u + (size_t) bi * 2048u;
        const size_t   first = base + 2u * r, last = base + 7u * 256u + 2u * r + 1u;
        const size_t   ref_base = (size_t) (row / 512u) * c.nb * 8192u + (size_t) b * 8192u +
                                  (size_t) ((row % 512u) / 128u) * 2048u;
        const uint32_t srow = row0 + 128u * bi;
        printf("[H328 prov] b=%u body plane 0x%06zx..0x%06zx (2 B at +256*cc, cc 0..7; low 0x%02x hi 0x%02x)"
               " scale w_d row %u idx %zu f16 0x%04x | reference plane 0x%06zx..0x%06zx scale row %u -> %s\n",
               b, first, last, c.wq[first], c.wq[first + 1], srow, (size_t) b * c.n_pad + srow,
               c.wd[(size_t) b * c.n_pad + srow], ref_base + 2u * r, ref_base + 7u * 256u + 2u * r + 1u,
               srow, (first == ref_base + 2u * r && last == ref_base + 7u * 256u + 2u * r + 1u) ? "same"
                                                                                                : "DIFF");
    }
    static const char * const vname[6] = {
        "faithful", "wbase B=1 (item stride)", "scale row0 dropped",
        "wbase rb dropped (item1<-item0)", "half-blend with item0 (state)",
        "shuffle parity l>>7 (act byte select)"
    };
    int    best = -1;
    double bestd = 0.0;
    printf("[H328 prov] body models at (row %u, col %u):\n", row, col);
    for (int v = 0; v < 6; ++v) {
        const std::vector<double> e   = h328_emulate(c, v);
        const double              val = e[(size_t) col * c.n + row];
        const double              e2  = std::fabs(g - val);
        if (best < 0 || e2 < bestd) {
            best  = v;
            bestd = e2;
        }
        printf("[H328 prov]   v%d %-42s %.9g |got-v|=%.3e%s\n", v, vname[v], val, e2,
               h328_close(g, val) ? "  <= MATCH" : "");
    }
    printf("[H328 prov] closest body model: v%d (%s), residual %.3e\n", best, vname[best], bestd);
    // does the value match the FULL output of another plane row (a wrong-row read)?
    const uint32_t cand[5] = {
        row >= 512u ? row - 512u : UINT32_MAX, row + 512u < c.n ? row + 512u : UINT32_MAX,
        (row & ~127u) | ((row & 127u) ^ 1u), row ^ 1u, row % 512u
    };
    for (uint32_t s = 0; s < 5; ++s) {
        if (cand[s] == UINT32_MAX || cand[s] == row || cand[s] >= c.n) {
            continue;
        }
        const double wc = h328_ref(c, cand[s], col);
        if (h328_close(g, wc)) {
            printf("[H328 prov] got matches the full output of row %u col %u (wrong-row read)\n", cand[s],
                   col);
        }
    }
}

static std::string h328_elf_path(const char * kname) {
    std::string n = kname;
    if (n.rfind("ggml_", 0) == 0) {
        n.erase(0, 5);
    }
    const char * dir = getenv("GGML_GAUDI_KERNEL_PATH");
    return std::string(dir != nullptr && dir[0] != '\0' ? dir : "./kernels") + "/" + n + "_gaudi2.o";
}

// h328: the per-row card diff rung.
int rung_q4t_perrow() {
    const char * kname = getenv("GAUDI_PERROW_KERNEL");
    if (kname == nullptr || kname[0] == '\0') {
        kname = "gemv_q4_0_lanes_tok_blk128probe";
    }
    uint32_t     shapes[8] = {};
    int          nshapes   = 0;
    const char * rows_env  = getenv("GAUDI_PERROW_ROWS");
    if (rows_env == nullptr || rows_env[0] == '\0') {
        rows_env = "512,1024";
    }
    for (const char * p = rows_env; *p != '\0' && nshapes < 8;) {
        char *              end = nullptr;
        const unsigned long v   = strtoul(p, &end, 0);
        if (end == p) {
            break;
        }
        if (v >= 128 && v <= 65536) {
            shapes[nshapes++] = (uint32_t) v;
        }
        p = end;
        while (*p == ',' || *p == ' ') {
            ++p;
        }
    }
    if (nshapes == 0) {
        printf("[H328 FAIL] bad GAUDI_PERROW_ROWS '%s'\n", rows_env);
        return 1;
    }

    // h331 Item 2: n_tok is the state-dependence discriminator. The launch grid
    // is (n_pad/512)*n_tok, so n_tok=1 restages the same rows as one column and
    // one item per 512-row block; row 128's rb=0 item is grid index 0 in every
    // case. Default 4 keeps the committed fixture byte-identical.
    uint32_t     ntok     = 4;
    const char * ntok_env = getenv("GAUDI_PERROW_NTOK");
    if (ntok_env != nullptr && ntok_env[0] != '\0') {
        char *              end = nullptr;
        const unsigned long v   = strtoul(ntok_env, &end, 0);
        if (end == ntok_env || *end != '\0' || v < 1 || v > 8) {
            printf("[H328 FAIL] bad GAUDI_PERROW_NTOK '%s' (expected 1..8; default 4)\n", ntok_env);
            return 1;
        }
        ntok = (uint32_t) v;
    }

    // The dry arm is pure CPU: it runs the h326 body models on the staged data
    // and is the pre-card non-vacuity proof (faithful 0 bad rows, every planted
    // defect named). No device, no ELF required.
    if (gemv_env_u32("GAUDI_PERROW_DRY", 0) != 0) {
        for (int i = 0; i < nshapes; ++i) {
            h328_case c;
            c.ntok = ntok;
            h328_stage(c, shapes[i]);
            printf("[H328 dry] shape rows=%u n_tok=%u k=%u grid=%u x 1 (nb=%u)\n", c.n, c.ntok, c.k,
                   (c.n_pad / 512u) * c.ntok, c.nb);
            for (int v = 0; v < 6; ++v) {
                const std::vector<double> e = h328_emulate(c, v);
                char                      tag[48];
                snprintf(tag, sizeof(tag), "dry-v%d", v);
                const h328_diff dr = h328_report(c, e, tag, false);
                printf("[H328 dry] variant %d: exact=%u bad=%u first=%d\n", v, dr.exact, dr.bad,
                       dr.first_row == UINT32_MAX ? -1 : (int) dr.first_row);
                if (v != 0 && dr.bad != 0) {
                    h328_provenance(c, e, dr);
                }
            }
        }
        return 0;
    }

    if (on_stub()) {
        printf("[H328] card-only rung: the stub has no blk128 arithmetic to diff\n");
        return 1;
    }
    const std::string elf = h328_elf_path(kname);
    {
        std::error_code ec;
        const auto      sz = std::filesystem::file_size(elf, ec);
        if (ec) {
            printf("[H328 FAIL] kernel ELF missing: %s\n", elf.c_str());
            return 1;
        }
        printf("[H328 elf] kernel=%s path=%s size=%llu\n", kname, elf.c_str(),
               (unsigned long long) sz);
    }

    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[H328 FAIL] open\n");
        return 1;
    }
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[H328 FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[H328 FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    int                  measured = 0;
    std::vector<double>  first_out;
    uint32_t             first_n = 0;
    for (int i = 0; i < nshapes; ++i) {
        h328_case c;
        c.ntok = ntok;
        h328_stage(c, shapes[i]);
        const uint64_t xq_bytes = (uint64_t) (c.k / 4u) * c.ntok * 4u;
        const uint64_t xd_bytes = (uint64_t) c.nb * c.ntok * 4u;
        const uint64_t wq_bytes = (uint64_t) c.wq.size();
        const uint64_t wd_bytes = (uint64_t) c.wd.size() * 2u;
        const uint64_t o_bytes  = (uint64_t) c.n * c.ntok * 4u;
        std::vector<int8_t> xq((size_t) xq_bytes, 0);
        for (uint32_t col = 0; col < c.ntok; ++col) {
            for (uint32_t i0 = 0; i0 < c.k / 4u; ++i0) {
                for (uint32_t j = 0; j < 4; ++j) {
                    xq[((size_t) col * (c.k / 4u) + i0) * 4u + j] =
                        c.q[((size_t) (4u * i0 + j)) * c.ntok + col];
                }
            }
        }
        const uint64_t sizes[5] = { xq_bytes, xd_bytes, wq_bytes, wd_bytes, o_bytes };
        uint64_t       va[5]    = {};
        bool           alloc_ok = true;
        for (int t = 0; t < 5; ++t) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[t], 0, true, false);
            va[t]            = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (va[t] == 0) {
                alloc_ok = false;
            }
        }
        if (!alloc_ok) {
            printf("[H328 FAIL] DRAM alloc shape %u - stop\n", c.n);
            break;
        }
        if (!(s.copy_h2d_direct(va[0], xq.data(), xq_bytes) &&
              s.copy_h2d_direct(va[1], c.xd.data(), xd_bytes) &&
              s.copy_h2d_direct(va[2], c.wq.data(), wq_bytes) &&
              s.copy_h2d_direct(va[3], c.wd.data(), wd_bytes))) {
            printf("[H328 FAIL] staging shape %u - stop\n", c.n);
            break;
        }
        gaudi_launch_desc desc = {};
        desc.kernel_name       = kname;
        desc.index_space[0]    = (c.n_pad / 512u) * c.ntok;
        desc.index_space[1]    = 1;
        desc.tensors[0]        = { va[0], { c.k / 4u, c.ntok, 0, 0, 0 }, 4, {} };
        desc.tensors[1]        = { va[1], { c.nb, c.ntok, 0, 0, 0 }, 4, {} };
        desc.tensors[2]        = { va[2], { (uint32_t) wq_bytes, 0, 0, 0, 0 }, 1, {} };
        desc.tensors[3]        = { va[3], { c.n_pad, c.nb, 0, 0, 0 }, 2, {} };
        desc.tensors[4]        = { va[4], { c.n, c.ntok, 0, 0, 0 }, 4, {} };
        desc.n_inputs          = 4;
        desc.n_outputs         = 1;
        printf("[H328 launch] shape rows=%u n_tok=%u k=%u nb=%u grid=%u parts=1 dcore0 kernel=%s\n", c.n,
               c.ntok, c.k, c.nb, desc.index_space[0], kname);
        if (l->launch(desc) != 0) {
            printf("[H328 FAIL] launch shape %u - stop\n", c.n);
            break;
        }
        std::vector<float> got_f((size_t) c.n * c.ntok, 0.0f);
        if (!s.copy_d2h_direct(got_f.data(), va[4], o_bytes)) {
            printf("[H328 FAIL] readback shape %u - stop\n", c.n);
            break;
        }
        std::vector<double> got(got_f.begin(), got_f.end());
        char                tag[32];
        snprintf(tag, sizeof(tag), "m=%u", c.n);
        const h328_diff d = h328_report(c, got, tag, true);
        if (d.bad != 0) {
            h328_provenance(c, got, d);
        }
        measured++;
        if (i == 0) {
            first_out = got;
            first_n   = c.n;
        } else if (first_n != 0) {
            const uint32_t lim = first_n < c.n ? first_n : c.n;
            uint32_t       same = 0;
            for (uint32_t row = 0; row < lim; ++row) {
                bool eq = true;
                for (uint32_t col = 0; col < c.ntok; ++col) {
                    if (got_f[(size_t) col * c.n + row] != (float) first_out[(size_t) col * first_n + row]) {
                        eq = false;
                    }
                }
                same += eq ? 1u : 0u;
            }
            printf("[H328 cross] rows 0..%u of m=%u bit-identical to m=%u: %u/%u\n", lim - 1u, c.n,
                   first_n, same, lim);
        }
    }
    delete l;
    hlthunk_close(fd);
    printf("[H328 done] shapes measured %d/%d\n", measured, nshapes);
    return measured > 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// h390 -- the f32 GEMV block form's PER-ROW card diff (gemv_f32_r{2,4,8,16})
//
// h388/h389 measured the VLM allowances (r8 = 25, r16 = 4, r2/r4 = 0) but the
// gate is a *growth* gate; h385 proved a spilled VLM writes rows wrong. This
// rung stages the exact descriptor the production dispatch builds for the
// block form (gaudi-ops.cpp:3889-3902):
//     x {K,n_tok} f32 | w {K,N} f32 | out {N,n_tok} f32,
//     grid ceil(N/R) x n_tok, rows-per-item R from the kernel name, n_tok == 1
// (the dispatch gates rows > 1 on a decode column count), and compares EVERY
// output row against a double reference over the same staged operands.
//
// The fixture is built exactly representable: x in half-integer steps, w in
// quarter-integer steps, |row sum| <= 2^18, so every partial sum is exact in
// f32 and a healthy row is bit-equal to the reference whatever the reduction
// order. The comparator keeps a 1e-6 relative band (the reduction's own
// rounding, and a guard against a future float form) and prints the raw max
// diff, the bad-row count, the first bad row and the per-128-row block map.
//
// Knobs: GAUDI_PERROW_KERNEL (default gemv_f32_r8; the ggml_ prefix is
// optional; R comes from the _rN suffix), GAUDI_PERROW_K (default 5120),
// GAUDI_PERROW_N (default 17408), GAUDI_PERROW_NTOK (default 1),
// GAUDI_PERROW_DRY=1 = the CPU comparator self-check (no card, no ELF).
// Card-only otherwise. h390.
// ---------------------------------------------------------------------------
static uint32_t h390_mix(uint32_t row, uint32_t kk) {
    uint32_t h = row * 2654435761u + kk * 40503u + 0x9E3779B9u;
    h ^= h >> 13;
    h *= 2246822519u;
    h ^= h >> 15;
    return h;
}

struct h390_case {
    uint32_t k    = 5120;
    uint32_t n    = 17408;
    uint32_t ntok = 1;
    uint32_t rows = 8;     // R, rows per work item (grid = ceil(n/R))
    std::vector<float> x;  // {k, ntok}: element (kk,c) at c*k + kk
    std::vector<float> w;  // {k, n}:    element (kk,row) at row*k + kk
};

// A non-periodic, exactly representable plane: x in {-1,-0.5,0,0.5,1},
// w a quarter-integer in [-50,50]. Every product and every partial sum is a
// multiple of 0.125 with |value| <= 2^18, so f32 represents them exactly.
static void h390_stage(h390_case & c) {
    c.x.assign((size_t) c.k * c.ntok, 0.0f);
    for (uint32_t col = 0; col < c.ntok; ++col) {
        for (uint32_t kk = 0; kk < c.k; ++kk) {
            c.x[(size_t) col * c.k + kk] =
                (float) ((int) (h390_mix(col + 1u, kk) % 5u) - 2) * 0.5f;
        }
    }
    c.w.assign((size_t) c.k * c.n, 0.0f);
    for (uint32_t row = 0; row < c.n; ++row) {
        for (uint32_t kk = 0; kk < c.k; ++kk) {
            c.w[(size_t) row * c.k + kk] =
                (float) ((int) (h390_mix(row, kk) % 401u) - 200) * 0.25f;
        }
    }
}

static double h390_ref(const h390_case & c, uint32_t row, uint32_t col) {
    const float * w = c.w.data() + (size_t) row * c.k;
    const float * x = c.x.data() + (size_t) col * c.k;
    double        acc = 0.0;
    for (uint32_t kk = 0; kk < c.k; ++kk) {
        acc += (double) w[kk] * (double) x[kk];
    }
    return acc;
}

static bool h390_close(double got, double want) {
    return std::fabs(got - want) <= 1e-6 * (1.0 + std::fabs(want));
}

struct h390_diff {
    uint32_t exact = 0, bad = 0, first_row = UINT32_MAX;
    double   first_got = 0.0, first_want = 0.0, max_diff = 0.0, exact_max = 0.0;
};

static h390_diff h390_report(const h390_case & c, const std::vector<double> & out, const char * tag,
                             uint32_t verbose_bad) {
    h390_diff             d;
    std::vector<uint32_t> blk((size_t) ((c.n + 127u) / 128u), 0);
    uint32_t              shown = 0;
    for (uint32_t row = 0; row < c.n; ++row) {
        bool   row_bad = false, have_first = false;
        double row_max = 0.0, fg = 0.0, fw = 0.0;
        for (uint32_t col = 0; col < c.ntok; ++col) {
            const double want = h390_ref(c, row, col);
            const double got  = out[(size_t) col * c.n + row];
            const double e    = std::fabs(got - want);
            if (e > row_max) {
                row_max = e;
            }
            if (!h390_close(got, want)) {
                row_bad = true;
                if (!have_first) {
                    have_first = true;
                    fg         = got;
                    fw         = want;
                }
            }
        }
        if (row_max > d.max_diff) {
            d.max_diff = row_max;
        }
        if (row_bad) {
            d.bad++;
            blk[row / 128u]++;
            if (d.first_row == UINT32_MAX) {
                d.first_row  = row;
                d.first_got  = fg;
                d.first_want = fw;
            }
            if (shown < verbose_bad) {
                printf("[H390 row] %s row=%u bad=1 got=%.9g want=%.9g maxdiff=%.3e\n", tag, row, fg,
                       fw, row_max);
                shown++;
            }
        } else {
            d.exact++;
            if (row_max > d.exact_max) {
                d.exact_max = row_max;
            }
            if (c.n <= 8u || row < 4u) {
                printf("[H390 row] %s row=%u bad=0 maxdiff=%.3e\n", tag, row, row_max);
            }
        }
    }
    if (d.first_row == UINT32_MAX) {
        printf("[H390 shape] %s rows=%u n_tok=%u k=%u R=%u grid=%u exact=%u bad=0 first_bad=- "
               "got=- want=- maxdiff=%.3e exact_maxdiff=%.3e\n",
               tag, c.n, c.ntok, c.k, c.rows, (c.n + c.rows - 1u) / c.rows, d.exact, d.max_diff,
               d.exact_max);
    } else {
        printf("[H390 shape] %s rows=%u n_tok=%u k=%u R=%u grid=%u exact=%u bad=%u first_bad=%u "
               "got=%.9g want=%.9g maxdiff=%.3e\n",
               tag, c.n, c.ntok, c.k, c.rows, (c.n + c.rows - 1u) / c.rows, d.exact, d.bad,
               d.first_row, d.first_got, d.first_want, d.max_diff);
    }
    printf("[H390 blocks] %s bad per 128-row block:", tag);
    for (size_t i = 0; i < blk.size(); ++i) {
        printf(" %zu:%u", i, blk[i]);
    }
    printf("\n");
    return d;
}

// Pre-card non-vacuity: the comparator must pass a faithful body and name the
// planted defects (a blanket-broken comparator fails variant 0; a vacuous one
// fails 1 and 2).
static int h390_dry() {
    int      fails = 0;
    h390_case c;
    c.k    = 256;
    c.n    = 512;
    c.ntok = 1;
    c.rows = 8;
    h390_stage(c);
    for (int v = 0; v < 3; ++v) {
        std::vector<double> out((size_t) c.ntok * c.n, 0.0);
        for (uint32_t col = 0; col < c.ntok; ++col) {
            for (uint32_t row = 0; row < c.n; ++row) {
                uint32_t wrow = row;
                if (v == 1 && row >= 128u && row < 256u) {
                    wrow = row - 128u;  // h385's signature: bi=1 reads block 0
                }
                if (v == 2) {
                    wrow = (row * 7u + 13u) % c.n;  // a permutation
                }
                double acc = 0.0;
                for (uint32_t kk = 0; kk < c.k; ++kk) {
                    acc += (double) c.w[(size_t) wrow * c.k + kk] * (double) c.x[(size_t) col * c.k + kk];
                }
                out[(size_t) col * c.n + row] = (double) (float) acc;
            }
        }
        char tag[32];
        snprintf(tag, sizeof(tag), "dry-v%d", v);
        const h390_diff d = h390_report(c, out, tag, 4);
        printf("[H390 dry] variant %d: exact=%u bad=%u first=%d\n", v, d.exact, d.bad,
               d.first_row == UINT32_MAX ? -1 : (int) d.first_row);
        if (v == 0 && d.bad != 0) {
            fails++;
        }
        if (v == 1 && (d.bad != 128u || d.first_row != 128u)) {
            fails++;
        }
        if (v == 2 && d.bad == 0) {
            fails++;
        }
    }
    printf("[H390 dry] comparator self-check %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

int rung_gemv_perrow() {
    const char * kname = getenv("GAUDI_PERROW_KERNEL");
    if (kname == nullptr || kname[0] == '\0') {
        kname = "gemv_f32_r8";
    }
    // R from the dispatch name (gemv_kernel_name -> ggml_gemv_f32_r{2,4,8,16});
    // "gemv_f32" with no suffix is R = 1.
    uint32_t R = 1;
    {
        const char *        p = strstr(kname, "_r");
        const unsigned long r = p != nullptr ? strtoul(p + 2, nullptr, 10) : 0;
        if (r == 2 || r == 4 || r == 8 || r == 16) {
            R = (uint32_t) r;
        }
    }
    h390_case c;
    c.k    = gemv_env_u32("GAUDI_PERROW_K", 5120);
    c.n    = gemv_env_u32("GAUDI_PERROW_N", 17408);
    c.ntok = gemv_env_u32("GAUDI_PERROW_NTOK", 1);
    c.rows = R;
    if (c.k == 0 || c.n == 0 || c.n < R || c.ntok < 1 || c.ntok > 8 || c.k > (1u << 22) ||
        c.n > (1u << 22) || (uint64_t) c.k * c.n > (1ull << 31)) {
        printf("[H390 FAIL] bad shape K=%u N=%u n_tok=%u R=%u\n", c.k, c.n, c.ntok, R);
        return 1;
    }
    printf("[H390 case] kernel=%s R=%u K=%u N=%u n_tok=%u grid=%u (production descriptor form)\n", kname,
           R, c.k, c.n, c.ntok, (c.n + R - 1u) / R);

    if (gemv_env_u32("GAUDI_PERROW_DRY", 0) != 0) {
        return h390_dry();
    }
    if (on_stub()) {
        printf("[H390] card-only rung: the stub has no f32 GEMV arithmetic to diff\n");
        return 1;
    }
    const std::string elf = h328_elf_path(kname);
    {
        std::error_code ec;
        const auto      sz = std::filesystem::file_size(elf, ec);
        if (ec) {
            printf("[H390 FAIL] kernel ELF missing: %s\n", elf.c_str());
            return 1;
        }
        printf("[H390 elf] kernel=%s path=%s size=%llu\n", kname, elf.c_str(),
               (unsigned long long) sz);
    }

    h390_stage(c);

    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[H390 FAIL] open\n");
        return 1;
    }
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        printf("[H390 FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) {
        printf("[H390 FAIL] launcher\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint64_t x_bytes = (uint64_t) c.x.size() * 4u;
    const uint64_t w_bytes = (uint64_t) c.w.size() * 4u;
    const uint64_t o_bytes = (uint64_t) c.n * c.ntok * 4u;
    uint64_t       va[3]   = {};
    const uint64_t sizes[3] = { x_bytes, w_bytes, o_bytes };
    for (int t = 0; t < 3; ++t) {
        const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[t], 0, true, false);
        va[t]            = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
        if (va[t] == 0) {
            printf("[H390 FAIL] DRAM alloc %d (alloc failed with free memory = aborted CS)\n", t);
            hlthunk_close(fd);
            return 1;
        }
    }
    std::vector<float> out0((size_t) c.n * c.ntok, -12345.0f);  // sentinel: proves the store
    if (!(s.copy_h2d_direct(va[0], c.x.data(), x_bytes) && s.copy_h2d_direct(va[1], c.w.data(), w_bytes) &&
          s.copy_h2d_direct(va[2], out0.data(), o_bytes))) {
        printf("[H390 FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    // exactly gaudi-ops.cpp:3889-3902, with the rank trim gaudi_tensor_view does
    gaudi_launch_desc desc = {};
    desc.kernel_name       = kname;
    desc.index_space[0]    = (c.n + c.rows - 1u) / c.rows;
    desc.index_space[1]    = c.ntok;
    desc.tensors[0]        = { va[0], { c.k, c.ntok > 1u ? c.ntok : 0u, 0, 0, 0 }, 4, {} };
    desc.tensors[1]        = { va[1], { c.k, c.n, 0, 0, 0 }, 4, {} };
    desc.tensors[2]        = { va[2], { c.n, c.ntok > 1u ? c.ntok : 0u, 0, 0, 0 }, 4, {} };
    desc.n_inputs          = 2;
    desc.n_outputs         = 1;
    printf("[H390 launch] kernel=%s space={%u,%u} x=%llu w=%llu o=%llu parts=1 dcore0\n", kname,
           desc.index_space[0], desc.index_space[1], (unsigned long long) x_bytes,
           (unsigned long long) w_bytes, (unsigned long long) o_bytes);
    if (l->launch(desc) != 0) {
        printf("[H390 FAIL] launch\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }
    std::vector<float> got_f((size_t) c.n * c.ntok, 0.0f);
    if (!s.copy_d2h_direct(got_f.data(), va[2], o_bytes)) {
        printf("[H390 FAIL] readback\n");
        delete l;
        hlthunk_close(fd);
        return 1;
    }
    uint32_t untouched = 0;
    for (size_t i = 0; i < got_f.size(); ++i) {
        untouched += got_f[i] == -12345.0f ? 1u : 0u;
    }
    printf("[H390 store] sentinel rows left unwritten: %u/%zu\n", untouched, got_f.size());

    const std::vector<double> got(got_f.begin(), got_f.end());
    const h390_diff           d = h390_report(c, got, "card", 32);
    delete l;
    hlthunk_close(fd);
    printf("[H390 done] kernel=%s bad=%u\n", kname, d.bad);
    return d.bad == 0 ? 0 : 2;
}

// h251: the q4_K gate+up PAIR as an spmu stimulus -- the production
// gemv_q4_k_lanes_gu descriptor (11 records: 9 inputs / 2 outputs, index space
// dim0 = 2*nrb), launched on one TPC. The single-projection spmu_q4x_fixture
// above allocates 7 buffers and ONE output, so it cannot launch the pair (13
// tensors once the S11 sync operands are appended). This is the pair-capable
// arm: 6 weight planes + 2 outputs, operands in the shipped kernel header's
// positional order (up half = a, gate half = b). GAUDI_Q4X_GU_KERNEL is the
// raw kernel name (the loader strips "ggml_" and appends "_gaudi2.o"), so the
// control arm is the shipped pair and the probe arms are the h251 ELFs.
struct spmu_q4x_gu_fixture {
    int               fd    = -1;
    launcher *        l     = nullptr;
    gaudi_launch_desc d     = {};
    std::string       kname;
    uint32_t          k     = 0;
    uint32_t          n     = 0;
    uint32_t          nb    = 0;
    uint32_t          parts = 1;
    uint32_t          mask  = 0x1;
    uint32_t          dcore = 0;
    uint32_t          warm  = 0;
};

static void spmu_q4x_gu_fixture_close(spmu_q4x_gu_fixture & f) {
    delete f.l;
    f.l = nullptr;
    if (f.fd >= 0) {
        hlthunk_close(f.fd);
        f.fd = -1;
    }
}

static bool spmu_q4x_gu_fixture_open(spmu_q4x_gu_fixture & f, const char * tag) {
    const char * body = getenv("GAUDI_Q4X_GU_KERNEL");
    f.kname = (body != nullptr && body[0] != '\0') ? body : "ggml_gemv_q4_k_lanes_gu";
    const uint32_t k = gemv_env_u32("GAUDI_Q4X_K", 14336);
    const uint32_t n = gemv_env_u32("GAUDI_Q4X_N", 4096);
    f.warm           = gemv_env_u32("GAUDI_SPMU_WARMUP", 3);
    if (k == 0 || n == 0 || k % 32 != 0 || n % 256 != 0) {
        printf("[%s FAIL] bad q4x_gu shape (K %u must be %%32, N %u must be %%256)\n", tag, k, n);
        return false;
    }
    const uint32_t nb = k / 32;
    const uint32_t nrb = n / 256;
    f.k = k;
    f.n = n;
    f.nb = nb;

    f.parts = 1;
    f.mask  = 0x1;
    f.dcore = 0;
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);

    f.fd = open_device_retry();
    if (f.fd < 0) {
        printf("[%s FAIL] open\n", tag);
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    hlthunk_session & s = gaudi_session_for_fd(f.fd);
    if (!s.ok()) {
        printf("[%s FAIL] session attach\n", tag);
        spmu_q4x_gu_fixture_close(f);
        return false;
    }

    const uint64_t xq_bytes = k;
    const uint64_t xd_bytes = (uint64_t) nb * 4;
    const uint64_t xs_bytes = (uint64_t) nb * 4;
    const uint64_t wq_bytes = (uint64_t) (k / 2) * n;
    const uint64_t wd_bytes = (uint64_t) n * nb * 2;
    const uint64_t wm_bytes = (uint64_t) n * nb * 2;
    const uint64_t o_bytes  = (uint64_t) n * 4;
    // [0]x_q [1]x_d [2]x_s [3..5]up w_q/w_d/w_m [6..8]gate w_q/w_d/w_m
    // [9]out up [10]out gate
    uint64_t        va[11]   = {};
    const uint64_t  sizes[11] = { xq_bytes, xd_bytes, xs_bytes, wq_bytes, wd_bytes, wm_bytes,
                                  wq_bytes, wd_bytes, wm_bytes, o_bytes, o_bytes };
    for (int i = 0; i < 11; i++) {
        const uint64_t h = hlthunk_device_memory_alloc(f.fd, sizes[i], 0, true, false);
        va[i]            = h != 0 ? hlthunk_device_memory_map(f.fd, h, 0) : 0;
        if (va[i] == 0) {
            printf("[%s FAIL] DRAM alloc %d\n", tag, i);
            spmu_q4x_gu_fixture_close(f);
            return false;
        }
    }  // handles leak with the process (bring-up rung)

    std::vector<int8_t>  act(k);
    std::vector<int8_t>  xq(k);
    std::vector<float>   xd(nb);
    std::vector<float>   xs(nb);
    std::vector<uint8_t> wq[2];
    std::vector<uint16_t> wd[2];
    std::vector<uint16_t> wm[2];
    std::vector<float>   out[2];
    for (int half = 0; half < 2; half++) {
        wq[half].assign(wq_bytes, 0);
        wd[half].assign((size_t) n * nb, 0);
        wm[half].assign((size_t) n * nb, 0);
        out[half].assign(n, -1.0f);
    }
    for (uint32_t kk = 0; kk < k; kk++) {
        act[kk] = (int8_t) (((kk * 7 + 11) % 61) - 30);
        xq[kk]  = act[kk];
    }
    for (uint32_t b = 0; b < nb; b++) {
        xd[b] = 0.5f + (float) (b % 5) * 0.25f;
        int sum = 0;
        for (uint32_t j = 0; j < 32; j++) {
            sum += act[b * 32 + j];
        }
        xs[b] = (float) sum;
    }
    // the q4x/_gu plane layout: plane position r carries the permuted logical
    // row; w_q at (m0+j)*n + r, w_d/w_m at b*n + row. `seed` gives the gate
    // half different data so a branch swap cannot pass the two spot-checks.
    const int      cw = 15;
    for (int half = 0; half < 2; half++) {
        const uint32_t seed = (uint32_t) half * 7;
        for (uint32_t r = 0; r < n; r++) {
            const uint32_t blk = r / 256, loc = r % 256;
            const uint32_t row = blk * 256 + (loc >> 2) + 64 * (loc & 3);
            for (uint32_t b = 0; b < nb; b++) {
                const uint32_t k0 = b * 32, m0 = b * 16;
                for (uint32_t j = 0; j < 16; j++) {
                    const uint8_t lo = (uint8_t) ((row * 3 + (k0 + j) * 5 + seed) & cw);
                    const uint8_t hi = (uint8_t) ((row * 3 + (k0 + j + 16) * 5 + seed) & cw);
                    wq[half][(size_t) (m0 + j) * n + r] = (uint8_t) (lo | (hi << 4));
                }
                wd[half][(size_t) b * n + row] =
                    ggml_fp32_to_fp16(0.25f + (float) ((row * 13 + b * 7 + seed) % 9) * 0.125f);
                wm[half][(size_t) b * n + row] =
                    ggml_fp32_to_fp16(0.125f + (float) ((row * 5 + b * 3 + seed) % 7) * 0.0625f);
            }
        }
    }
    if (!(s.copy_h2d_direct(va[0], xq.data(), xq_bytes) &&
          s.copy_h2d_direct(va[1], xd.data(), xd_bytes) &&
          s.copy_h2d_direct(va[2], xs.data(), xs_bytes) &&
          s.copy_h2d_direct(va[3], wq[0].data(), wq_bytes) &&
          s.copy_h2d_direct(va[4], wd[0].data(), wd_bytes) &&
          s.copy_h2d_direct(va[5], wm[0].data(), wm_bytes) &&
          s.copy_h2d_direct(va[6], wq[1].data(), wq_bytes) &&
          s.copy_h2d_direct(va[7], wd[1].data(), wd_bytes) &&
          s.copy_h2d_direct(va[8], wm[1].data(), wm_bytes) &&
          s.copy_h2d_direct(va[9], out[0].data(), o_bytes) &&
          s.copy_h2d_direct(va[10], out[1].data(), o_bytes))) {
        printf("[%s FAIL] staging\n", tag);
        spmu_q4x_gu_fixture_close(f);
        return false;
    }

    f.l = create_hlthunk_launcher(f.fd);
    if (f.l == nullptr) {
        printf("[%s FAIL] launcher\n", tag);
        spmu_q4x_gu_fixture_close(f);
        return false;
    }

    f.d = {};
    f.d.kernel_name    = f.kname.c_str();
    f.d.index_space[0] = 2 * nrb;  // [0, nrb) = up, [nrb, 2*nrb) = gate
    f.d.index_space[1] = 1;        // one token column
    f.d.tensors[0]     = { va[0], { k, 1, 0, 0, 0 }, 1, {} };
    f.d.tensors[1]     = { va[1], { nb, 1, 0, 0, 0 }, 4, {} };
    f.d.tensors[2]     = { va[2], { nb, 1, 0, 0, 0 }, 4, {} };
    f.d.tensors[3]     = { va[3], { (uint32_t) wq_bytes, 0, 0, 0, 0 }, 1, {} };
    f.d.tensors[4]     = { va[4], { n, nb, 0, 0, 0 }, 2, {} };
    f.d.tensors[5]     = { va[5], { n, nb, 0, 0, 0 }, 2, {} };
    f.d.tensors[6]     = { va[6], { (uint32_t) wq_bytes, 0, 0, 0, 0 }, 1, {} };
    f.d.tensors[7]     = { va[7], { n, nb, 0, 0, 0 }, 2, {} };
    f.d.tensors[8]     = { va[8], { n, nb, 0, 0, 0 }, 2, {} };
    f.d.tensors[9]     = { va[9], { n, 1, 0, 0, 0 }, 4, {} };
    f.d.tensors[10]    = { va[10], { n, 1, 0, 0, 0 }, 4, {} };
    f.d.n_inputs       = 9;
    f.d.n_outputs      = 2;

    if (f.l->launch(f.d) != 0 || !s.copy_d2h_direct(out[0].data(), va[9], o_bytes) ||
        !s.copy_d2h_direct(out[1].data(), va[10], o_bytes)) {
        printf("[%s FAIL] launch/readback\n", tag);
        spmu_q4x_gu_fixture_close(f);
        return false;
    }
    bool both_ok = true;
    for (int half = 0; half < 2; half++) {
        const uint32_t seed         = (uint32_t) half * 7;
        uint32_t       bad          = 0;
        const uint32_t rows_checked = n < 8 ? n : 8;
        for (uint32_t row = 0; row < rows_checked; row++) {
            double want = 0;
            for (uint32_t b = 0; b < nb; b++) {
                double blk_sum = 0;
                for (uint32_t j = 0; j < 32; j++) {
                    const uint32_t kk   = b * 32 + j;
                    const int      code = (row * 3 + kk * 5 + seed) & cw;
                    blk_sum += (double) act[kk] * (double) code;
                }
                const float wdv = ggml_fp16_to_fp32(wd[half][(size_t) b * n + row]);
                const float wmv = ggml_fp16_to_fp32(wm[half][(size_t) b * n + row]);
                want += (double) xd[b] * (wdv * blk_sum - wmv * xs[b]);
            }
            if (fabs(out[half][row] - want) > 1e-3 * fabs(want) + 1e-2) {
                if (bad < 4) {
                    printf("[%s q4x_gu spot FAIL] half %c row %u out %f want %f\n", tag,
                           half == 0 ? 'a' : 'b', row, out[half][row], want);
                }
                bad++;
            }
        }
        printf("[%s q4x_gu %s] half %c spot-check %s (%u bad of %u)\n", tag, f.kname.c_str(),
               half == 0 ? 'a' : 'b', bad == 0 ? "PASS" : "FAIL", bad, rows_checked);
        if (bad != 0) {
            both_ok = false;
        }
    }
    if (!both_ok) {
        spmu_q4x_gu_fixture_close(f);
        return false;
    }

    printf("[%s] q4x_gu stimulus: kernel=%s K=%u N=%u nrb=%u parts=%u mask=0x%x (dcore %u)"
           " warmup %u\n",
           tag, f.kname.c_str(), k, n, nrb, f.parts, f.mask, f.dcore, f.warm);
    return true;
}

static bool spmu_q4x_gu_fixture_run(spmu_q4x_gu_fixture & f, uint32_t n, const char * tag,
                                   double * med, double * lo, double * hi) {
    if (n == 0) {
        return true;
    }
    std::vector<double> us(n);
    for (uint32_t i = 0; i < n; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = f.l->launch(f.d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[%s FAIL] launch %u\n", tag, i);
            return false;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    if (med != nullptr) {
        *med = us[us.size() / 2];
    }
    if (lo != nullptr) {
        *lo = us.front();
    }
    if (hi != nullptr) {
        *hi = us.back();
    }
    return true;
}

struct spmu_mx_fixture {
    int               fd   = -1;
    launcher *        l    = nullptr;
    gaudi_launch_desc d    = {};
    std::string       kname;
    uint32_t          k    = 0;
    uint32_t          n    = 0;
    uint32_t          nb   = 0;
    uint32_t          parts = 1;
    uint32_t          mask  = 0x1;
    uint32_t          dcore = 0;
    uint32_t          warm  = 0;
};

static void spmu_mx_fixture_close(spmu_mx_fixture & f) {
    delete f.l;
    f.l = nullptr;
    if (f.fd >= 0) {
        hlthunk_close(f.fd);
        f.fd = -1;
    }
}

static bool spmu_mx_fixture_open(spmu_mx_fixture & f, const char * tag) {
    const uint32_t k = gemv_env_u32("GAUDI_MX_K", 14336);
    const uint32_t n = gemv_env_u32("GAUDI_MX_N", 4096);
    f.warm           = gemv_env_u32("GAUDI_SPMU_WARMUP", 3);
    if (k == 0 || n == 0 || k % 32 != 0 || n % 256 != 0) {
        printf("[%s FAIL] bad mx shape (K %u must be %%32, N %u must be %%256)\n", tag, k, n);
        return false;
    }
    const uint32_t nb = k / 32;
    f.k = k;
    f.n = n;
    f.nb = nb;

    // single-TPC launch: the counter is dcore0/TPC0's EML (see spmu_q8_fixture_open)
    f.parts = 1;
    f.mask  = 0x1;
    f.dcore = 0;
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);

    f.fd = open_device_retry();
    if (f.fd < 0) {
        printf("[%s FAIL] open\n", tag);
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    hlthunk_session & s = gaudi_session_for_fd(f.fd);
    if (!s.ok()) {
        printf("[%s FAIL] session attach\n", tag);
        spmu_mx_fixture_close(f);
        return false;
    }

    const uint64_t xq_bytes = k;
    const uint64_t xd_bytes = (uint64_t) nb * 4;         // f32 per 32-block
    const uint64_t wq_bytes = (uint64_t) (k / 2) * n;    // packed nibbles, flat
    const uint64_t wd_bytes = (uint64_t) n * nb * 4;     // f32 per (row, block)
    const uint64_t lut_bytes = 256;
    const uint64_t o_bytes  = (uint64_t) n * 4;
    uint64_t xq_va = 0, xd_va = 0, wq_va = 0, wd_va = 0, lut_va = 0, o_va = 0;
    {
        const uint64_t sizes[6] = { xq_bytes, xd_bytes, wq_bytes, wd_bytes, lut_bytes, o_bytes };
        uint64_t *     vas[6]   = { &xq_va, &xd_va, &wq_va, &wd_va, &lut_va, &o_va };
        for (int i = 0; i < 6; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(f.fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(f.fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[%s FAIL] DRAM alloc %d\n", tag, i);
                spmu_mx_fixture_close(f);
                return false;
            }
        }  // handles leak with the process (bring-up rung)
    }

    // E2M1 doubled decode values (gemv_mxfp4_lanes_gaudi2.c header / ggml
    // kvalues_fp4), replicated 16x over the 256-byte LUT exactly as the host
    // repack leaves it.
    static const int8_t kvals[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    std::vector<int8_t> xq(k);
    std::vector<float>  xd(nb);
    std::vector<uint8_t> wq((size_t) (k / 2) * n);
    std::vector<float>  wd((size_t) n * nb);
    std::vector<uint8_t> lut(256);
    std::vector<float>  out(n, -1.0f);
    for (uint32_t kk = 0; kk < k; kk++) {
        xq[kk] = (int8_t) (((kk * 7 + 11) % 61) - 30);
    }
    for (uint32_t b = 0; b < nb; b++) {
        xd[b] = 0.5f + (float) (b % 5) * 0.25f;
    }
    for (uint32_t i = 0; i < 256; i++) {
        lut[i] = (uint8_t) kvals[i & 15];
    }
    // the q8 fixture's row interleave verbatim: plane position r holds logical
    // row row(r); the packed byte (m0+j)*NP + r carries that logical row's two
    // nibble codes (elements k0+j and k0+j+16).
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t blk = r / 256, loc = r % 256;
        const uint32_t row = blk * 256 + (loc >> 2) + 64 * (loc & 3);
        for (uint32_t b = 0; b < nb; b++) {
            const uint32_t k0 = b * 32, m0 = b * 16;
            for (uint32_t j = 0; j < 16; j++) {
                const uint8_t lo = (uint8_t) ((row * 3 + (k0 + j) * 5) & 0xF);
                const uint8_t hi = (uint8_t) ((row * 3 + (k0 + j + 16) * 5) & 0xF);
                wq[(size_t) (m0 + j) * n + r] = (uint8_t) (lo | (hi << 4));
            }
            wd[(size_t) b * n + row] = (float) (1 << (b % 3));  // 2^(e-128), e = 128..130
        }
    }
    if (!(s.copy_h2d_direct(xq_va, xq.data(), xq_bytes) &&
          s.copy_h2d_direct(xd_va, xd.data(), xd_bytes) &&
          s.copy_h2d_direct(wq_va, wq.data(), wq_bytes) &&
          s.copy_h2d_direct(wd_va, wd.data(), wd_bytes) &&
          s.copy_h2d_direct(lut_va, lut.data(), lut_bytes) &&
          s.copy_h2d_direct(o_va, out.data(), o_bytes))) {
        printf("[%s FAIL] staging\n", tag);
        spmu_mx_fixture_close(f);
        return false;
    }

    f.l = create_hlthunk_launcher(f.fd);
    if (f.l == nullptr) {
        printf("[%s FAIL] launcher\n", tag);
        spmu_mx_fixture_close(f);
        return false;
    }
    // 2026-11-12: raw-name override for the mx ablation probes (same planes + LUT)
    {
        const char * v = getenv("GAUDI_SPMU_MX_KERNEL");
        f.kname           = (v != nullptr && v[0] != '\0') ? v : probe_body_default(PF_SPMU_MX);
    }
    f.d               = {};
    f.d.kernel_name   = f.kname.c_str();
    f.d.index_space[0] = (n + 255) / 256;
    f.d.index_space[1] = 1;  // an unset dim1 empties the column loop (K16)
    f.d.tensors[0]     = { xq_va, { k, 1, 0, 0, 0 }, 1, {} };
    f.d.tensors[1]     = { xd_va, { nb, 1, 0, 0, 0 }, 4, {} };
    f.d.tensors[2]     = { wq_va, { (uint32_t) ((uint64_t) (k / 2) * n), 0, 0, 0, 0 }, 1, {} };  // flat bytes
    f.d.tensors[3]     = { wd_va, { n, nb, 0, 0, 0 }, 4, {} };
    f.d.tensors[4]     = { lut_va, { 256, 0, 0, 0, 0 }, 1, {} };
    f.d.tensors[5]     = { o_va, { n, 1, 0, 0, 0 }, 4, {} };
    f.d.n_inputs       = 5;
    f.d.n_outputs      = 1;

    if (f.l->launch(f.d) != 0 || !s.copy_d2h_direct(out.data(), o_va, o_bytes)) {
        printf("[%s FAIL] launch/readback\n", tag);
        spmu_mx_fixture_close(f);
        return false;
    }
    {  // first-rows spot-check against a double reference (the q8 form)
        uint32_t       bad          = 0;
        const uint32_t rows_checked = n < 8 ? n : 8;
        for (uint32_t row = 0; row < rows_checked; row++) {
            double want = 0;
            for (uint32_t kk = 0; kk < k; kk++) {
                const uint32_t b  = kk / 32;
                const int8_t    kv = kvals[(row * 3 + kk * 5) & 0xF];
                want += (double) xq[kk] * xd[b] * kv * wd[(size_t) b * n + row];
            }
            if (fabs(out[row] - want) > 1e-3 * fabs(want) + 1e-2) {
                printf("[%s mx] row %u: got %g want %g\n", tag, row, out[row], want);
                bad++;
            }
        }
        printf("[%s mx %s] spot-check (first rows checked)\n", tag, bad == 0 ? "PASS" : "FAIL");
        // 2026-11-12: the mx ablation arms are wrong-arithmetic BY DESIGN
        if (bad != 0 && gemv_env_u32("GAUDI_MX_NOSCHECK", 0) != 0) {
            printf("[%s mx] spot-check skipped by GAUDI_MX_NOSCHECK (ablation arm)\n", tag);
            bad = 0;
        }
        if (bad != 0) {
            spmu_mx_fixture_close(f);
            return false;
        }
    }

    printf("[%s] mx stimulus: kernel=%s K=%u N=%u parts=%u mask=0x%x (dcore %u) warmup %u\n",
           tag, f.kname.c_str(), k, n, f.parts, f.mask, f.dcore, f.warm);
    return true;
}

static bool spmu_mx_fixture_run(spmu_mx_fixture & f, uint32_t n, const char * tag, double * med,
                                double * lo, double * hi) {
    if (n == 0) {
        return true;
    }
    std::vector<double> us(n);
    for (uint32_t i = 0; i < n; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = f.l->launch(f.d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[%s FAIL] launch %u\n", tag, i);
            return false;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    if (med != nullptr) {
        *med = us[us.size() / 2];
    }
    if (lo != nullptr) {
        *lo = us.front();
    }
    if (hi != nullptr) {
        *hi = us.back();
    }
    return true;
}

// T21: the FA decode stimulus -- the LUT-exp + serial-chain body the static
// audit found at 1.59x its slot bound (K50's target). Setup lifted verbatim
// from rung_fattn_kv (same descriptor, same LCG fixture), pinned to one TPC
// for counter attribution; defaults are the h12 shape (kv 4096, dk 64) so a
// single-TPC launch stays in the milliseconds.
struct spmu_fa_fixture {
    int               fd   = -1;
    launcher *        l    = nullptr;
    gaudi_launch_desc d    = {};
    uint32_t          kv   = 0;
    uint32_t          nq   = 0;
    uint32_t          parts = 1;
    uint32_t          mask  = 0x1;
    uint32_t          dcore = 0;
    uint32_t          warm  = 0;
};

static void spmu_fa_fixture_close(spmu_fa_fixture & f) {
    delete f.l;
    f.l = nullptr;
    if (f.fd >= 0) {
        hlthunk_close(f.fd);
        f.fd = -1;
    }
}

static bool spmu_fa_fixture_open(spmu_fa_fixture & f, const char * tag) {
    const uint32_t kv  = gemv_env_u32("GAUDI_FA_KV", 4096);
    const uint32_t nhk = gemv_env_u32("GAUDI_FA_NHK", 8);
    const uint32_t gqa = gemv_env_u32("GAUDI_FA_GQA", 1);
    const uint32_t dk  = gemv_env_u32("GAUDI_FA_DK", 64);
    const uint32_t nt  = gemv_env_u32("GAUDI_FA_NT", 1);
    if (kv == 0 || nhk == 0 || gqa == 0 || nt == 0 || nt > kv ||
        (dk != 64 && dk != 128 && dk != 256)) {
        printf("[%s FAIL] bad fa shape kv=%u nhk=%u gqa=%u dk=%u nt=%u\n", tag, kv, nhk, gqa, dk, nt);
        return false;
    }
    const uint32_t nq = nhk * gqa;
    f.kv   = kv;
    f.nq   = nq;
    f.warm = gemv_env_u32("GAUDI_SPMU_WARMUP", 3);

    f.parts = 1;
    f.mask  = 0x1;
    f.dcore = 0;
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    setenv("GGML_GAUDI_TPC_DCORE_MASK", "0x1", 1);

    f.fd = open_device_retry();
    if (f.fd < 0) {
        printf("[%s FAIL] open\n", tag);
        return false;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    hlthunk_session & s = gaudi_session_for_fd(f.fd);
    if (!s.ok()) {
        printf("[%s FAIL] session attach\n", tag);
        spmu_fa_fixture_close(f);
        return false;
    }

    const uint64_t q_bytes  = (uint64_t) dk * nt * nq * 4;
    const uint64_t kvb_bytes = (uint64_t) dk * nhk * kv * 2;
    const uint64_t m_bytes  = (uint64_t) kv * nt * 2;
    const uint64_t o_bytes  = q_bytes;
    uint64_t q_va = 0, k_va = 0, v_va = 0, m_va = 0, sc_va = 0, o_va = 0;
    {
        const uint64_t sizes[6] = { q_bytes, kvb_bytes, kvb_bytes, m_bytes, 4, o_bytes };
        uint64_t *     vas[6]   = { &q_va, &k_va, &v_va, &m_va, &sc_va, &o_va };
        for (int i = 0; i < 6; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(f.fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(f.fd, h, 0) : 0;
            if (*vas[i] == 0) {
                printf("[%s FAIL] DRAM alloc %d\n", tag, i);
                spmu_fa_fixture_close(f);
                return false;
            }
        }
    }

    // rung_fattn_kv's LCG fixture, verbatim (pseudo-random on purpose)
    std::vector<float>    q((size_t) dk * nt * nq), out((size_t) dk * nt * nq, 0.0f);
    std::vector<uint16_t> kb((size_t) dk * nhk * kv), vb((size_t) dk * nhk * kv), mb((size_t) kv * nt);
    float                 scale = 0.125f;
    auto f16 = [](float x) {
        return (uint16_t) ggml_fp32_to_fp16(x);
    };
    uint32_t seed = 0x4641544eu;
    auto     rnd  = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return (float) ((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    for (size_t i = 0; i < q.size(); i++) {
        q[i] = rnd();
    }
    for (size_t i = 0; i < kb.size(); i++) {
        kb[i] = f16(rnd());
        vb[i] = f16(rnd());
    }
    for (size_t i = 0; i < mb.size(); i++) {
        mb[i] = f16(0.1f * (float) ((i % 5)));  // dense mask
    }

    if (!s.copy_h2d_direct(q_va, q.data(), q_bytes) || !s.copy_h2d_direct(k_va, kb.data(), kvb_bytes) ||
        !s.copy_h2d_direct(v_va, vb.data(), kvb_bytes) || !s.copy_h2d_direct(m_va, mb.data(), m_bytes) ||
        !s.copy_h2d_direct(sc_va, &scale, 4)) {
        printf("[%s FAIL] staging\n", tag);
        spmu_fa_fixture_close(f);
        return false;
    }

    f.l = create_hlthunk_launcher(f.fd);
    if (f.l == nullptr) {
        printf("[%s FAIL] launcher\n", tag);
        spmu_fa_fixture_close(f);
        return false;
    }

    // rung_fattn_kv's descriptor verbatim: K/V {DK, heads, n_kv}, head stride
    // spanning a whole head's rows
    const uint32_t head_stride = dk * kv;
    // h115: body seam. The bare name is the original LUT-exp ELF; h113 shipped
    // ..._chains2 as the dispatch default, so the fingerprint table needs a way
    // to point this fixture at each ELF. Default unchanged.
    const char * fa_kernel = getenv("GAUDI_SPMU_FA_KERNEL");
    if (fa_kernel == nullptr || fa_kernel[0] == '\0') {
        fa_kernel = probe_body_default(PF_SPMU_FA);
    }
    f.d               = {};
    f.d.kernel_name   = fa_kernel;
    f.d.index_space[0] = nq * nt;
    f.d.index_space[1] = nt;
    f.d.tensors[0]     = { q_va, { dk, nt, nq, 0, 0 }, 4, { 1, dk, (uint32_t) (dk * nt), 0, 0 } };
    f.d.tensors[1]     = { k_va, { dk, nhk, kv, 0, 0 }, 2, { 1, head_stride, dk, 0, 0 } };
    f.d.tensors[2]     = { v_va, { dk, nhk, kv, 0, 0 }, 2, { 1, head_stride, dk, 0, 0 } };
    f.d.tensors[3]     = { m_va, { kv, nt, 0, 0, 0 }, 2, { 1, nt > 1 ? kv : 0u, 0, 0, 0 } };
    f.d.tensors[4]     = { sc_va, { 1, 0, 0, 0, 0 }, 4, {} };
    f.d.tensors[5]     = { o_va, { dk, nt, nq, 0, 0 }, 4, { 1, dk, (uint32_t) (dk * nt), 0, 0 } };
    f.d.n_inputs       = 5;
    f.d.n_outputs      = 1;

    if (f.l->launch(f.d) != 0 || !s.copy_d2h_direct(out.data(), o_va, o_bytes)) {
        printf("[%s FAIL] launch/readback\n", tag);
        spmu_fa_fixture_close(f);
        return false;
    }
    {  // sanity: finite and non-trivial (the body is card-verified; this is a
        // delivery check, not the NMSE gate -- rung_fattn_kv owns that)
        double acc = 0.0;
        bool   bad = false;
        for (size_t i = 0; i < out.size(); i++) {
            if (!std::isfinite(out[i])) {
                bad = true;
                break;
            }
            acc += fabs(out[i]);
        }
        printf("[%s fa %s] sanity (finite, mean |out| %.4f)\n", tag, (!bad && acc > 0.0) ? "PASS" : "FAIL",
               acc / (double) out.size());
        if (bad || acc == 0.0) {
            spmu_fa_fixture_close(f);
            return false;
        }
    }

    printf("[%s] fa stimulus: kernel=%s kv=%u nhk=%u gqa=%u dk=%u nt=%u parts=%u"
           " mask=0x%x (dcore %u) warmup %u\n",
           tag, fa_kernel, kv, nhk, gqa, dk, nt, f.parts, f.mask, f.dcore, f.warm);
    return true;
}

static bool spmu_fa_fixture_run(spmu_fa_fixture & f, uint32_t n, const char * tag, double * med,
                                double * lo, double * hi) {
    if (n == 0) {
        return true;
    }
    std::vector<double> us(n);
    for (uint32_t i = 0; i < n; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = f.l->launch(f.d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            printf("[%s FAIL] launch %u\n", tag, i);
            return false;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    if (med != nullptr) {
        *med = us[us.size() / 2];
    }
    if (lo != nullptr) {
        *lo = us.front();
    }
    if (hi != nullptr) {
        *hi = us.back();
    }
    return true;
}

// ⑨ spmu_probe (h86 / T20) — the event-type statistical profiler.
//
// Phase shape (per gaudi2_config_spmu): enable=1 programs event_types[0..n-1]
// and starts the counters; enable=0 stops them and copies back
//   output[0..N-3] events, output[N-2] PMOVSSET, output[N-1] 64-bit cycles
// with N = output_size/8 and events_num = N-2 <= 6.
//
// Falsifier from the plan: an event set that is nonzero while the kernel runs
// and (near) zero in an idle window. The rung takes the idle sample first
// (enable -> read with no launches), then the running sample (enable -> N
// launches -> read), so both live in one invocation and one debug session.
//
// Event numbers default to the first three the driver's own source documents
// (gaudi2_coresight.c gaudi2_nic1_spmu_stats_event_types[] = {5, 6, 8, 9}); the
// EML/TPC blocks may decode them differently, which is exactly what the card
// answers. GAUDI_SPMU_EV0/_EV1/_EV2 (or _EVENTS_N up to 6) override.
int rung_spmu_probe() {
    const uint32_t runs = gemv_env_u32("GAUDI_SPMU_RUNS", 100);
    if (runs == 0) {
        printf("[SPMU FAIL] GAUDI_SPMU_RUNS=0\n");
        return 1;
    }

    // h92: which stimulus runs between the two counter samples. `stream` is
    // h86/h88's stream_load plane and stays the default, unchanged, so its
    // numbers remain the calibration control; `gemv` launches the shipped GEMV
    // descriptor built exactly as rung_gemv_perf builds it. h94: `q8` launches
    // the q8_0 decode descriptor built as rung_q8_perf builds it. h108: `q8s`
    // launches the SHIPPED split-K body (static SPU 37/38 = the only body that
    // binds on the SPU slot); `q8` with GAUDI_Q8_SPLITK keeps its meaning (the
    // K22 probe body), so the T21 split-K column stays comparable.
    const char * stim_env  = getenv("GAUDI_SPMU_STIM");
    const char * stim      = (stim_env != nullptr && stim_env[0] != '\0') ? stim_env : "stream";
    const bool   stim_gemv = strcmp(stim, "gemv") == 0;
    const bool   stim_q8s  = strcmp(stim, "q8s") == 0;
    const bool   stim_q8   = strcmp(stim, "q8") == 0 || stim_q8s;
    const bool   stim_mx   = strcmp(stim, "mx") == 0;
    const bool   stim_fa   = strcmp(stim, "fa") == 0;
    const bool   stim_q6k  = strcmp(stim, "q6k") == 0;
    const bool   stim_q4x  = strcmp(stim, "q4x") == 0;
    const bool   stim_q4x_gu = strcmp(stim, "q4x_gu") == 0;
    if (!stim_gemv && !stim_q8 && !stim_mx && !stim_fa && !stim_q6k && !stim_q4x && !stim_q4x_gu &&
        strcmp(stim, "stream") != 0) {
        printf("[SPMU FAIL] unknown GAUDI_SPMU_STIM '%s' (stream | gemv | q8 | q8s | mx | fa | q6k | q4x | q4x_gu)\n", stim);
        return 1;
    }
    // only the stream control warms up inside the counted window (h86/h88);
    // gemv, q8, mx, fa, q6k, q4x and q4x_gu warm up before the counter is enabled
    const bool stim_stream = !stim_gemv && !stim_q8 && !stim_mx && !stim_fa && !stim_q6k && !stim_q4x &&
                             !stim_q4x_gu;
    // the launch count is GAUDI_GEMV_RUNS for the gemv stimulus when set, else
    // GAUDI_SPMU_RUNS, so one counter arm still has one sample count
    const uint32_t launches = stim_gemv ? gemv_env_u32("GAUDI_GEMV_RUNS", runs) : runs;
    if (launches == 0) {
        printf("[SPMU FAIL] 0 launches (GAUDI_GEMV_RUNS/GAUDI_SPMU_RUNS)\n");
        return 1;
    }

    counters_fixture  f;
    spmu_gemv_fixture g;
    spmu_q8_fixture   q;
    spmu_mx_fixture   mx;
    spmu_fa_fixture   fa;
    spmu_q6k_fixture  q6k;
    spmu_q4x_fixture  q4x;
    spmu_q4x_gu_fixture q4x_gu;
    bool              opened = false;
    if (stim_gemv) {
        opened = spmu_gemv_fixture_open(g, "SPMU");
    } else if (stim_q8) {
        opened = spmu_q8_fixture_open(q, "SPMU", stim_q8s);
    } else if (stim_mx) {
        opened = spmu_mx_fixture_open(mx, "SPMU");
    } else if (stim_fa) {
        opened = spmu_fa_fixture_open(fa, "SPMU");
    } else if (stim_q6k) {
        opened = spmu_q6k_fixture_open(q6k, "SPMU");
    } else if (stim_q4x) {
        opened = spmu_q4x_fixture_open(q4x, "SPMU");
    } else if (stim_q4x_gu) {
        opened = spmu_q4x_gu_fixture_open(q4x_gu, "SPMU");
    } else {
        opened = counters_fixture_open(f, "SPMU");
    }
    if (!opened) {
        return 1;
    }
    const int      stim_fd    = stim_gemv ? g.fd
                                    : (stim_q8 ? q.fd
                                    : (stim_mx ? mx.fd
                                    : (stim_fa ? fa.fd
                                    : (stim_q6k ? q6k.fd
                                    : (stim_q4x ? q4x.fd
                                    : (stim_q4x_gu ? q4x_gu.fd : f.fd))))));
    const uint32_t stim_parts = stim_gemv ? g.parts
                                    : (stim_q8 ? q.parts
                                    : (stim_mx ? mx.parts
                                    : (stim_fa ? fa.parts
                                    : (stim_q6k ? q6k.parts
                                    : (stim_q4x ? q4x.parts
                                    : (stim_q4x_gu ? q4x_gu.parts : f.parts))))));
    const uint32_t stim_mask  = stim_gemv ? g.mask
                                    : (stim_q8 ? q.mask
                                    : (stim_mx ? mx.mask
                                    : (stim_fa ? fa.mask
                                    : (stim_q6k ? q6k.mask
                                    : (stim_q4x ? q4x.mask
                                    : (stim_q4x_gu ? q4x_gu.mask : f.mask))))));
    const uint32_t stim_dcore = stim_gemv ? g.dcore
                                    : (stim_q8 ? q.dcore
                                    : (stim_mx ? mx.dcore
                                    : (stim_fa ? fa.dcore
                                    : (stim_q6k ? q6k.dcore
                                    : (stim_q4x ? q4x.dcore
                                    : (stim_q4x_gu ? q4x_gu.dcore : f.dcore))))));
    const uint32_t stim_warm  = stim_gemv ? g.warm
                                    : (stim_q8 ? q.warm
                                    : (stim_mx ? mx.warm
                                    : (stim_fa ? fa.warm
                                    : (stim_q6k ? q6k.warm
                                    : (stim_q4x ? q4x.warm
                                    : (stim_q4x_gu ? q4x_gu.warm : f.warm))))));
    const auto     stim_close = [&] {
        if (stim_gemv) {
            spmu_gemv_fixture_close(g);
        } else if (stim_q8) {
            spmu_q8_fixture_close(q);
        } else if (stim_mx) {
            spmu_mx_fixture_close(mx);
        } else if (stim_fa) {
            spmu_fa_fixture_close(fa);
        } else if (stim_q6k) {
            spmu_q6k_fixture_close(q6k);
        } else if (stim_q4x) {
            spmu_q4x_fixture_close(q4x);
        } else if (stim_q4x_gu) {
            spmu_q4x_gu_fixture_close(q4x_gu);
        } else {
            counters_fixture_close(f);
        }
    };
    const auto stim_run = [&](uint32_t cnt, double * med, double * lo, double * hi) -> bool {
        if (stim_gemv) {
            return spmu_gemv_fixture_run(g, cnt, "SPMU", med, lo, hi);
        }
        if (stim_q8) {
            return spmu_q8_fixture_run(q, cnt, "SPMU", med, lo, hi);
        }
        if (stim_mx) {
            return spmu_mx_fixture_run(mx, cnt, "SPMU", med, lo, hi);
        }
        if (stim_fa) {
            return spmu_fa_fixture_run(fa, cnt, "SPMU", med, lo, hi);
        }
        if (stim_q6k) {
            return spmu_q6k_fixture_run(q6k, cnt, "SPMU", med, lo, hi);
        }
        if (stim_q4x) {
            return spmu_q4x_fixture_run(q4x, cnt, "SPMU", med, lo, hi);
        }
        if (stim_q4x_gu) {
            return spmu_q4x_gu_fixture_run(q4x_gu, cnt, "SPMU", med, lo, hi);
        }
        return counters_fixture_run(f, cnt, "SPMU", med, lo, hi);
    };
    printf("[SPMU] stimulus %s\n", stim);

    const uint32_t reg = gemv_env_u32("GAUDI_SPMU_REG", spmu_reg_for_dcore(stim_dcore));
    uint32_t       nevents = gemv_env_u32("GAUDI_SPMU_EVENTS_N", 3);
    if (nevents > 6) {
        printf("[SPMU] GAUDI_SPMU_EVENTS_N=%u > 6 (SPMU_MAX_COUNTERS), clamped\n", nevents);
        nevents = 6;
    }
    hl_debug_params_spmu sp{};
    const uint64_t ev_default[3] = { 5, 6, 8 };
    for (uint32_t i = 0; i < nevents; i++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "GAUDI_SPMU_EV%u", i);
        sp.event_types[i] = counters_env_u64(nm, i < 3 ? ev_default[i] : 0);
    }
    sp.event_types_num   = nevents;
    sp.pmtrc_val         = gemv_env_u32("GAUDI_SPMU_PMTRC", 0);
    sp.trc_ctrl_host_val = gemv_env_u32("GAUDI_SPMU_TRC_CTRL", 0);
    sp.trc_en_host_val   = gemv_env_u32("GAUDI_SPMU_TRC_EN", 0);

    const uint32_t nwords = nevents + 2;  // events + overflow + cycles
    printf("[SPMU] reg_idx %u (dcore %u, TPC EML), events [%llu %llu %llu] n=%u, %u launches,"
           " parts %u mask 0x%x\n",
           reg, stim_dcore, (unsigned long long) sp.event_types[0],
           (unsigned long long) sp.event_types[1], (unsigned long long) sp.event_types[2], nevents,
           launches, stim_parts, stim_mask);

    hl_debug_args mode{};
    mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
    mode.enable = 1;
    errno       = 0;
    int rc      = hlthunk_debug(stim_fd, &mode);
    const int mode_errno = rc == 0 ? 0 : errno;
    printf("[SPMU] SET_MODE enable=1 rc %d errno %d %s\n", rc, mode_errno,
           counters_errno_name(mode_errno));
    if (rc != 0) {
        printf("[SPMU FAIL] no debug mode: %s\n", counters_errno_name(mode_errno));
        stim_close();
        return 1;
    }

    // one issue/read pair; prints rc and errno, returns rc
    const auto spmu_issue = [&](uint32_t enable, void * out, uint32_t out_size) -> int {
        hl_debug_args a{};
        a.op          = GAUDI_HL_DEBUG_OP_SPMU;
        a.input_ptr   = (uint64_t) (uintptr_t) &sp;
        a.input_size  = sizeof(sp);
        a.output_ptr  = (uint64_t) (uintptr_t) out;
        a.output_size = out_size;
        a.reg_idx     = reg;
        a.enable      = enable;
        errno         = 0;
        const int r   = hlthunk_debug(stim_fd, &a);
        const int e   = r == 0 ? 0 : errno;
        printf("[SPMU] %s rc %d errno %d %s\n", enable != 0 ? "config" : "read ", r, e,
               counters_errno_name(e));
        return r;
    };

    // T21 sweep: GAUDI_SPMU_SWEEP=<exclusive max event id> decodes the event
    // vocabulary by differential probing. Programs batches of up to 6
    // consecutive event ids, takes an idle and a running sample per batch, and
    // prints delta, delta/launch and delta/cycle per event id -- so a column
    // that tracks the stimulus's static slot occupancy (Load/VPU/SPU, the
    // tables in protential-optimization.md §2) names itself. One invocation
    // covers the whole id space for one stimulus; run it once per stimulus
    // (stream | gemv | q8 | q8s | mx | fa | q6k) and join the columns. The default
    // path below (no GAUDI_SPMU_SWEEP) is unchanged, so the calibration arms
    // stay comparable.
    // See agent-plans/llama.cpp/gaudi/gaudi-runtime-profiling.md §3.
    const uint32_t sweep_max = gemv_env_u32("GAUDI_SPMU_SWEEP", 0);
    if (sweep_max > 0) {
        printf("[SPMU] sweep: event ids [0, %u) in batches of 6, %u launches each, stimulus %s\n",
               sweep_max, launches, stim);
        printf("[SPMU] sweep columns: event | idle | running | delta | delta/launch | delta/cycle"
               " | med_us\n");
        for (uint32_t base = 0; base < sweep_max; base += 6) {
            const uint32_t batch = (sweep_max - base < 6) ? sweep_max - base : 6;
            sp.event_types_num   = batch;
            for (uint32_t i = 0; i < batch; i++) {
                sp.event_types[i] = base + i;
            }
            uint64_t sidle[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (spmu_issue(1, nullptr, 0) != 0 || spmu_issue(0, sidle, (batch + 2) * 8) != 0) {
                printf("[SPMU FAIL] sweep batch %u: arm rejected\n", base);
                stim_close();
                return 1;
            }
            if (!stim_stream && !stim_run(stim_warm, nullptr, nullptr, nullptr)) {
                stim_close();
                return 1;
            }
            if (spmu_issue(1, nullptr, 0) != 0) {
                printf("[SPMU FAIL] sweep batch %u: re-enable rejected\n", base);
                stim_close();
                return 1;
            }
            if (stim_stream && !stim_run(stim_warm, nullptr, nullptr, nullptr)) {
                stim_close();
                return 1;
            }
            double smed = 0.0, slo = 0.0, shi = 0.0;
            if (!stim_run(launches, &smed, &slo, &shi)) {
                stim_close();
                return 1;
            }
            uint64_t srun[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (spmu_issue(0, srun, (batch + 2) * 8) != 0) {
                printf("[SPMU FAIL] sweep batch %u: read rejected\n", base);
                stim_close();
                return 1;
            }
            const uint64_t scyc = srun[batch + 1] - sidle[batch + 1];
            for (uint32_t i = 0; i < batch; i++) {
                const long long delta = (long long) (srun[i] - sidle[i]);
                printf("[SPMU] sweep %3u | %10llu | %12llu | %12lld | %12.1f | %8.4f | %8.2f\n",
                       base + i, (unsigned long long) sidle[i], (unsigned long long) srun[i], delta,
                       (double) delta / (double) launches,
                       scyc > 0 ? (double) delta / (double) scyc : 0.0, smed);
            }
        }
        printf("[SPMU] sweep done -- join this column with the other stimuli and the static slot"
               " table (gaudi-runtime-profiling.md §3)\n");
        stim_close();
        return 0;
    }

    // idle sample: configure, read immediately (the negative control)
    uint64_t idle[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (spmu_issue(1, nullptr, 0) != 0 || spmu_issue(0, idle, nwords * 8) != 0) {
        printf("[SPMU FAIL] idle arm: SPMU is not usable on this device+driver (see errno)\n");
        stim_close();
        return 1;
    }

    // gemv/q8 warmup runs BEFORE the counter is enabled, so the counted delta
    // covers exactly `launches`; the stream arm keeps h86/h88's order (warmup
    // inside the window) so its numbers stay byte-identical.
    if (!stim_stream && !stim_run(stim_warm, nullptr, nullptr, nullptr)) {
        stim_close();
        return 1;
    }

    // running sample: configure, launch, read
    if (spmu_issue(1, nullptr, 0) != 0) {
        printf("[SPMU FAIL] running arm: re-enable rejected\n");
        stim_close();
        return 1;
    }
    if (stim_stream && !stim_run(stim_warm, nullptr, nullptr, nullptr)) {
        stim_close();
        return 1;
    }
    double med = 0.0, lo = 0.0, hi = 0.0;
    if (!stim_run(launches, &med, &lo, &hi)) {
        stim_close();
        return 1;
    }
    uint64_t run[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (spmu_issue(0, run, nwords * 8) != 0) {
        printf("[SPMU FAIL] running arm: read rejected\n");
        stim_close();
        return 1;
    }

    for (uint32_t i = 0; i < nevents; i++) {
        printf("[SPMU] event[%u] type %llu: idle %llu -> running %llu (delta %lld)\n", i,
               (unsigned long long) sp.event_types[i], (unsigned long long) idle[i],
               (unsigned long long) run[i], (long long) (run[i] - idle[i]));
    }
    printf("[SPMU] overflow idle %llu running %llu | cycles idle %llu running %llu\n",
           (unsigned long long) idle[nevents], (unsigned long long) run[nevents],
           (unsigned long long) idle[nevents + 1], (unsigned long long) run[nevents + 1]);
    if (stim_gemv) {
        // the falsifier's numbers: weights once (the claim), activation once,
        // output. The f32-family kernels read the whole K activation per output
        // row, so the "re-read" column is the same plane re-read N times; the
        // measured ratio names which regime the launch is in.
        const uint64_t w_bytes    = g.w_bytes;
        const uint64_t x_once     = g.x_bytes;
        const uint64_t o_bytes    = g.out_n * 4;
        const uint64_t exp_once   = w_bytes + x_once + o_bytes;
        const uint64_t exp_reread = w_bytes + (uint64_t) g.n * g.k * g.xesz + o_bytes;
        const long long counted   = (long long) (run[0] - idle[0]);
        const double per_launch   = (double) counted / (double) launches;
        const double gbps         = med > 0.0 ? per_launch / (med * 1e-6) / 1e9 : 0.0;
        printf("[SPMU] expected/launch: weights %.3f MB + activation-once %.4f MB + out %.6f MB"
               " = %.4f MB (activation re-read per row would add %.3f MB -> %.4f MB)\n",
               (double) w_bytes / 1e6, (double) x_once / 1e6, (double) o_bytes / 1e6,
               (double) exp_once / 1e6, (double) (exp_reread - exp_once) / 1e6,
               (double) exp_reread / 1e6);
        printf("[SPMU] counted event[0] type %llu: %lld B over %u launches = %.1f B/launch"
               " | ratio %.4f vs once, %.4f vs re-read | %.1f GB/s at %.1f us/launch\n",
               (unsigned long long) sp.event_types[0], counted, launches, per_launch,
               per_launch / (double) exp_once, per_launch / (double) exp_reread, gbps, med);
    } else if (stim_q8) {
        // the q8_0 byte planes (rung_q8_perf's totals): weights are
        // wq = n*k plus wd = n*(k/32)*2, the activation is xq = k plus
        // xd = (k/32)*4, the output is n*4*(splitk ?: 1). "Re-read" is the
        // activation plane re-read once per output row — the regime the f32
        // arm contrasts; split-K adds only the partials already in o_bytes.
        const uint64_t w_bytes    = q.wq_bytes + q.wd_bytes;
        const uint64_t x_once     = q.x_bytes;
        const uint64_t o_bytes    = q.o_bytes;
        const uint64_t exp_once   = w_bytes + x_once + o_bytes;
        const uint64_t exp_reread = w_bytes + (uint64_t) q.n * x_once + o_bytes;
        const long long counted   = (long long) (run[0] - idle[0]);
        const double per_launch   = (double) counted / (double) launches;
        // GB/s from the *expected* bytes at the measured median. Event 5 is a
        // relative meter (h92), so no counter-derived GB/s is printed at all.
        const double gbps         = med > 0.0 ? (double) exp_once / (med * 1e-6) / 1e9 : 0.0;
        printf("[SPMU q8] planes/launch: weights %llu B (wq %llu + wd %llu) + activation-once"
               " %llu B (xq %llu + xd %llu) + out %llu B = %llu B once\n",
               (unsigned long long) w_bytes, (unsigned long long) q.wq_bytes,
               (unsigned long long) q.wd_bytes, (unsigned long long) x_once,
               (unsigned long long) q.xq_bytes, (unsigned long long) q.xd_bytes,
               (unsigned long long) o_bytes, (unsigned long long) exp_once);
        printf("[SPMU q8] activation re-read per row would add %llu B -> %llu B"
               " (kernel %s splitk %u)\n", (unsigned long long) (exp_reread - exp_once),
               (unsigned long long) exp_reread, q.kname.c_str(), q.splitk);
        printf("[SPMU q8] counted event[0] type %llu: %lld over %u launches = %.1f B/launch"
               " | ratio %.6f vs once, %.6f vs re-read (relative meter, NOT a byte count)\n",
               (unsigned long long) sp.event_types[0], counted, launches, per_launch,
               per_launch / (double) exp_once, per_launch / (double) exp_reread);
        printf("[SPMU q8] %.1f GB/s at %.1f us/launch median (from the %llu B once expectation,"
               " not from event[0])\n", gbps, med, (unsigned long long) exp_once);
    } else {
        printf("[SPMU] wall %.1f us/run median (min %.1f max %.1f) | N x plane = %.2f MB\n", med, lo,
               hi, (double) runs * f.plane_bytes / 1e6);
    }

    bool any_run = false;
    for (uint32_t i = 0; i < nevents; i++) {
        any_run = any_run || run[i] != 0;
    }
    stim_close();
    if (!any_run) {
        printf("[SPMU FAIL] no event type produced a nonzero count while the kernel ran —"
               " SPMU closes on this card for this event set (try GAUDI_SPMU_EV0..2 / _REG)\n");
        return 1;
    }
    printf("[SPMU PASS] event counters moved while the kernel ran\n");
    return 0;
}

// ⓛ tpc_replay — run the captured HCK program verbatim, on its own memory image.
//
// The oracle captured *every* SRAM staging copy of a real HCK run, each named
// `lindma_<n>_dst_<addr>.bin` (§24). Replaying only the CB image reproduces
// nothing: the descriptor points at the kernel (SRAM+0), four tensor buffers and
// the aux blob, all staged by separate copies. This rung stages the whole set at
// their captured addresses, then submits TPC0's program directly on qid 20 and
// reports which descriptors' buffers changed.
//
//   GAUDI_TPC_REPLAY  directory with the captured lindma_*.bin blobs (required)
//   GAUDI_TPC_SLEEP   ms to wait after the CB completes (default 100)
//   GAUDI_RPL_DIRECT  0 = submit the capture's CpDma CB, 1 (default) = submit
//                     the program bytes as the chunk

struct replay_blob {
    uint64_t             dst;
    std::vector<uint8_t> data;
};

// staged content for [addr, addr+len), or false when no blob covers it
static bool staged_bytes(const std::vector<replay_blob> & blobs, uint64_t addr, uint8_t * out,
                         size_t len) {
    for (const auto & b : blobs) {
        if (addr >= b.dst && addr + len <= b.dst + b.data.size()) {
            memcpy(out, b.data.data() + (addr - b.dst), len);
            return true;
        }
    }
    return false;
}

int rung_tpc_replay() {
    const char * dir = getenv("GAUDI_TPC_REPLAY");
    if (dir == nullptr || dir[0] == '\0') {
        printf("[RPL FAIL] GAUDI_TPC_REPLAY=<blobs dir> is required\n");
        return 1;
    }
    std::vector<replay_blob> blobs;
    std::error_code          ec;
    for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("lindma_", 0) != 0 || e.path().extension() != ".bin") {
            continue;
        }
        const size_t at = name.find("_dst_");
        if (at == std::string::npos) {
            continue;
        }
        replay_blob b;
        b.dst = strtoull(name.c_str() + at + 5, nullptr, 16);
        FILE * f = fopen(e.path().string().c_str(), "rb");
        if (f == nullptr) {
            continue;
        }
        uint8_t chunk[4096];
        size_t  n;
        while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
            b.data.insert(b.data.end(), chunk, chunk + n);
        }
        fclose(f);
        blobs.push_back(std::move(b));
    }
    if (blobs.empty()) {
        printf("[RPL FAIL] no lindma_*.bin blobs in %s\n", dir);
        return 1;
    }

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[RPL FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[RPL FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);

    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[RPL FAIL] hw_ip\n");
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t sram = hw.sram_base_address;

    // A/B aid: replace the reference's kernel .text (the blob staged at SRAM+0)
    // with ours, keeping the reference descriptor — isolates "does our code
    // execute at all" from "is our descriptor right".
    if (const char * kpath = getenv("GAUDI_RPL_KERNEL"); kpath != nullptr && kpath[0] != '\0') {
        std::vector<uint8_t> kelf;
        FILE *               kf = fopen(kpath, "rb");
        if (kf == nullptr) {
            printf("[RPL FAIL] cannot open kernel %s\n", kpath);
            hlthunk_close(fd);
            return 1;
        }
        uint8_t chunk[4096];
        size_t  n;
        while ((n = fread(chunk, 1, sizeof(chunk), kf)) > 0) {
            kelf.insert(kelf.end(), chunk, chunk + n);
        }
        fclose(kf);
        tpc_elf     tpc;
        std::string err;
        if (!load_tpc_elf(kelf.data(), kelf.size(), tpc, err)) {
            printf("[RPL FAIL] %s: %s\n", kpath, err.c_str());
            hlthunk_close(fd);
            return 1;
        }
        bool swapped = false;
        for (auto & b : blobs) {
            if (b.dst == sram && b.data.size() >= tpc.tpc_binary_size) {
                memcpy(b.data.data(), tpc.tpc_binary, tpc.tpc_binary_size);
                swapped = true;
            }
        }
        printf("[RPL %s] kernel swap: %s (%u B) at SRAM+0\n", swapped ? "INFO" : "FAIL",
               tpc.kernel_name.c_str(), tpc.tpc_binary_size);
        if (!swapped) {
            hlthunk_close(fd);
            return 1;
        }
    }

    // the CB image is the blob that starts with a CpDma packet
    const replay_blob * cb_img = nullptr;
    for (const auto & b : blobs) {
        if (b.data.size() >= 16) {
            uint32_t d1;
            memcpy(&d1, b.data.data() + 4, 4);
            if (((d1 >> 24) & 0x1F) == 0x5) {
                cb_img = &b;
                break;
            }
        }
    }
    if (cb_img == nullptr) {
        printf("[RPL FAIL] no CB image (CpDma) among the blobs\n");
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t prog_va = cb_img->dst + 0x1000;
    printf("[RPL INFO] %zu blobs, cb image at 0x%llx, program at 0x%llx (sram 0x%llx)\n",
           blobs.size(), (unsigned long long) cb_img->dst, (unsigned long long) prog_va,
           (unsigned long long) sram);

    uint32_t sleep_ms = 100;
    if (const char * v = getenv("GAUDI_TPC_SLEEP"); v != nullptr && v[0] != '\0') {
        sleep_ms = (uint32_t) strtoul(v, nullptr, 0);
    }

    for (const auto & b : blobs) {
        if (b.dst < sram || b.dst + b.data.size() > sram + hw.sram_size) {
            printf("[RPL FAIL] blob dst 0x%llx out of SRAM\n", (unsigned long long) b.dst);
            hlthunk_close(fd);
            return 1;
        }
        if (!sram_write(fd, s, b.dst, b.data.data(), b.data.size(), "blob")) {
            printf("[RPL FAIL] staging 0x%llx\n", (unsigned long long) b.dst);
            hlthunk_close(fd);
            return 1;
        }
    }

    // decode the descriptor out of the program: tensor 0's base comes from the
    // WReg32 at 0xB5DC, the other 1496 bytes from the WRegBulk at 0xB5E0
    const std::vector<uint8_t> prog(cb_img->data.begin() + 0x1000,
                                    cb_img->data.begin() + 0x1000 + 1848);
    uint32_t tensor0_lo = 0;
    tpc::desc d         = {};
    bool      have_desc = false;
    {
        size_t off = 0;
        while (off + 8 <= prog.size()) {
            uint32_t d0, d1;
            memcpy(&d0, prog.data() + off, 4);
            memcpy(&d1, prog.data() + off + 4, 4);
            const uint32_t op  = (d1 >> 24) & 0x1F;
            const uint32_t reg = (d1 >> 8) & 0xFFFF;
            if (op == 0x2 && reg == tpc::qm_tensor_0 + 4) {
                const size_t bytes = 8 * (d0 & 0xFFFF);
                if (bytes == sizeof(d) - 4) {
                    memcpy(reinterpret_cast<uint8_t *>(&d) + 4, prog.data() + off + 8, bytes);
                    d.tensors[0].base_addr_lo = tensor0_lo;
                    have_desc                 = true;
                }
                break;
            }
            if (op == 0x1 && reg == tpc::qm_tensor_0) {
                tensor0_lo = d0;
            }
            if (op == 0x2 || op == 0x10) {
                off += 8 + 8 * (d0 & 0xFFFF);
            } else if (op == 0x3 || op == 0x7 || op == 0x5 || op == 0xE || op == 0xF || op == 0x13) {
                off += 16;
            } else if (op == 0x9) {
                off += 24;
            } else {
                off += 8;
            }
        }
    }
    if (!have_desc) {
        printf("[RPL FAIL] no 0xB5E0 bulk descriptor in the program\n");
        hlthunk_close(fd);
        return 1;
    }

    const bool direct = getenv("GAUDI_RPL_DIRECT") == nullptr || atoi(getenv("GAUDI_RPL_DIRECT")) != 0;
    uint64_t   cb_va   = prog_va;
    uint32_t   cb_size = 1848;
    if (!direct) {
        cb::builder c;
        c.cp_dma(prog_va, 1848, cb::barrier::none);
        c.align_to(64);
        cb_size = (uint32_t) c.bytes().size();
        cb_va   = cb_img->dst + cb_img->data.size();  // past the image
        if (!sram_write(fd, s, cb_va, c.bytes().data(), cb_size, "cb")) {
            printf("[RPL FAIL] staging cb\n");
            hlthunk_close(fd);
            return 1;
        }
    } else {
        printf("[RPL INFO] direct submission of the program as the chunk\n");
    }

    const uint32_t qid   = g_qid_override ? g_qid_override : 20u;
    const uint64_t seq   = s.submit_at(cb_va, cb_size, qid);
    uint32_t       st    = 0;
    const bool     cs_ok = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &st);
    printf("[RPL %s] replay qid %u (seq %llu, status %u)\n", cs_ok ? "PASS" : "FAIL", qid,
           (unsigned long long) seq, st);

    usleep((useconds_t) sleep_ms * 1000);

    // per-tensor diff against the staged image (a hung CB after tpc_execute
    // still means the TPC ran, so read back regardless of the CS result)
    static const uint32_t elem_bytes[4] = {1, 2, 4, 8};
    bool                  any_changed   = false;
    for (uint32_t i = 0; i < 16; i++) {
        const tpc::tensor_desc & t = d.tensors[i];
        if (t.base_addr_lo == 0 && t.base_addr_hi == 0) {
            continue;
        }
        const uint64_t base = ((uint64_t) t.base_addr_hi << 32) | t.base_addr_lo;
        uint64_t       n    = 1;
        for (uint32_t k = 0; k < 5; k++) {
            if (t.dim[k][0] != 0) {
                n *= t.dim[k][0];
            }
        }
        const uint64_t bytes = n * elem_bytes[t.config & 3];
        if (bytes == 0 || bytes > 0x100000 || base < sram || base + bytes > sram + hw.sram_size) {
            printf("[RPL INFO] T%u base=0x%llx (%llu B) skipped\n", i, (unsigned long long) base,
                   (unsigned long long) bytes);
            continue;
        }
        std::vector<uint8_t> got(bytes, 0), want(bytes, 0xEE);
        if (!sram_read(fd, s, base, got.data(), bytes)) {
            printf("[RPL FAIL] readback T%u\n", i);
            continue;
        }
        const bool have_want = staged_bytes(blobs, base, want.data(), bytes);
        size_t     diff      = 0;
        size_t     first     = bytes;
        for (uint64_t k = 0; k < bytes; k++) {
            if (got[k] != (have_want ? want[k] : (uint8_t) 0)) {
                if (first == bytes) {
                    first = (size_t) k;
                }
                diff++;
            }
        }
        printf("[RPL INFO] T%u base=0x%llx %llu B cfg=0x%08x dims=%u,%u,%u,%u,%u: %zu differ%s\n", i,
               (unsigned long long) base, (unsigned long long) bytes, t.config, t.dim[0][0],
               t.dim[1][0], t.dim[2][0], t.dim[3][0], t.dim[4][0], diff,
               have_want ? "" : " (not staged)");
        if (first + 16 <= bytes) {
            uint32_t gw[4] = {0, 0, 0, 0}, ww[4] = {0, 0, 0, 0};
            memcpy(gw, got.data() + first, 16);
            if (have_want) {
                memcpy(ww, want.data() + first, 16);
            }
            float gf[4], wf[4];
            memcpy(gf, gw, 16);
            memcpy(wf, ww, 16);
            printf("[RPL INFO]   first diff @0x%zx: got %08x %08x %08x %08x (f32 %.4f %.4f %.4f "
                   "%.4f)\n",
                   first, gw[0], gw[1], gw[2], gw[3], gf[0], gf[1], gf[2], gf[3]);
            if (have_want) {
                printf("[RPL INFO]   staged          %08x %08x %08x %08x (f32 %.4f %.4f %.4f "
                       "%.4f)\n",
                       ww[0], ww[1], ww[2], ww[3], wf[0], wf[1], wf[2], wf[3]);
            }
        }
        any_changed = any_changed || diff != 0;
    }
    printf("[RPL %s] the TPC %s the operand buffers\n", any_changed ? "PASS" : "FAIL",
           any_changed ? "wrote" : "did not write");
    hlthunk_close(fd);
    return any_changed ? 0 : 1;
}

// ⓗ qman_reset — §H4 M1. The driver leaves the ARC firmware unloaded, so a
// QMAN submission has nothing to run until the cores are halted and the QMANs
// are reset (scal's own first two init steps). This rung halts the launch
// core, submits scal's exact resetQMANs() program over the v1 user-CB path,
// and waits — the substrate the whole FW bring-up rides on.
int rung_qman_reset() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[QMR FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[QMR FAIL] session attach\n");
        return 1;
    }

    const uint32_t qid = g_qid_override ? g_qid_override : s.launch_qid();
    const uint32_t cpu = gaudi2_queue_to_arc_cpu(qid);
    const bool     pdma = qid == gaudi2_pdma_qid(0) || qid == gaudi2_pdma_qid(1);
    printf("[QMR INFO] qid %u -> arc cpu %u (%s)\n", qid, cpu, pdma ? "pdma" : "tpc/compute");

    std::string err;
    const uint32_t cores[1] = { cpu };
    if (!scal_init_halt_cores(fd, cores, 1, &err)) {
        printf("[QMR FAIL] halt core %u: %s\n", cpu, err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    printf("[QMR INFO] core %u halted\n", cpu);

    // the envelope transport needs running FW, so force the direct-CS path
    const char * prev = getenv("GAUDI_SUBMIT");
    const std::string prev_val = prev != nullptr ? prev : "";
    setenv("GAUDI_SUBMIT", "legacy", 1);

    const qman_reset_program prog = build_qman_reset_program(pdma);
    int rc = 1;
    if (prog.size == 0) {
        printf("[QMR FAIL] reset program does not fit the CB builder output\n");
    } else {
        hlthunk_session::cb_buffer cb;
        if (!s.alloc_cb(cb, prog.size)) {
            printf("[QMR FAIL] cb alloc\n");
        } else {
            memcpy(cb.host, prog.bytes, prog.size);
            const uint64_t seq = s.submit(cb, prog.size, qid);
            printf("[QMR INFO] submitted %u bytes on qid %u (seq %llu)\n", prog.size, qid,
                   (unsigned long long) seq);
            uint32_t   status = 0xFFFF;
            const bool ok     = seq != 0 && s.wait(seq, g_timeout_us, &status);
            printf("[QMR %s] reset program %s (status %u)\n", ok ? "PASS" : "FAIL",
                   ok ? "completed" : "did NOT complete", status);
            rc = ok ? 0 : 1;
            s.free_cb(cb);
        }
    }

    if (prev != nullptr) {
        setenv("GAUDI_SUBMIT", prev_val.c_str(), 1);
    } else {
        unsetenv("GAUDI_SUBMIT");
    }
    hlthunk_close(fd);
    if (rc != 0) {
        printf("[QMR INFO] triage: timeout with a fresh driver load is expected until "
               "resetQMANs+loadFWImage run in one go in the same process; a stuck CS wedges "
               "opens until the driver is reloaded\n");
    }
    return rc;
}

// fw_image — H4 M2 (parser half): read and validate the production ARC FW
// images scal loads. Pure host-side; no device access.
int rung_fw_image() {
    const std::string dir = g_fw_dir.empty() ? "/opt/habanalabs/engines_fw" : g_fw_dir;
    // h209: the MME completion image is the FW under test; parse it here so the
    // pre-card gate can confirm it is a valid image without a device.
    const char * names[] = { "sched_cmpt_media.bin", "eng_tpc_cmpt.bin", "eng_mme_cmpt.bin" };
    int rc = 0;
    for (const char * name : names) {
        const std::string path = dir + "/" + name;
        fw_image          img;
        std::string       err;
        if (!scal_init_load_fw_image(path, img, &err)) {
            printf("[FWI FAIL] %s: %s\n", name, err.c_str());
            rc = 1;
            continue;
        }
        printf("[FWI INFO] %s: %s FW v%u.%u (specs 0x%x), dccm %u B in %u chunk(s), hbm %u B\n", name,
               img.scheduler ? "scheduler" : "engine", img.meta.major_version, img.meta.minor_version,
               img.meta.specs_version, img.meta.dccm_section_size, img.dccm_chunks, img.meta.hbm_section_size);
        printf("[FWI INFO] %s: dccm[0..7]=%02x%02x%02x%02x %02x%02x%02x%02x\n", name, img.dccm[0], img.dccm[1],
               img.dccm[2], img.dccm[3], img.dccm[4], img.dccm[5], img.dccm[6], img.dccm[7]);
    }
    printf("[FWI %s] images %s\n", rc == 0 ? "PASS" : "FAIL", rc == 0 ? "parsed" : "rejected");
    return rc;
}

// fw_load — H4 M2 (device half): halt the cores and put the parsed images into
// the ARC DCCMs, verifying by readback. Still no config, so the cores stay
// halted and the FW does not run yet.
int rung_fw_load() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[FWL FAIL] open\n");
        return 1;
    }
    const std::string dir = g_fw_dir.empty() ? "/opt/habanalabs/engines_fw" : g_fw_dir;

    fw_image    sched;
    fw_image    eng;
    std::string err;
    if (!scal_init_load_fw_image(dir + "/sched_cmpt_media.bin", sched, &err)) {
        printf("[FWL FAIL] scheduler image: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    if (!scal_init_load_fw_image(dir + "/eng_tpc_cmpt.bin", eng, &err)) {
        printf("[FWL FAIL] engine image: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }

    const uint32_t sched_core = CPU_ID_SCHED_ARC0;
    const uint32_t tpc_core   = CPU_ID_TPC_QMAN_ARC0;  // the launch qid's ARC
    const uint32_t cores[2]   = { sched_core, tpc_core };
    if (!scal_init_halt_cores(fd, cores, 2, &err)) {
        printf("[FWL FAIL] halt: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    printf("[FWL INFO] halted cores %u (sched) and %u (tpc)\n", sched_core, tpc_core);

    int rc = 0;
    if (!scal_init_load_dccm(fd, sched_core, sched, true, &err)) {
        printf("[FWL FAIL] sched dccm (0x%llx): %s\n",
               (unsigned long long) scal_init_dccm_block(sched_core), err.c_str());
        rc = 1;
    } else {
        printf("[FWL PASS] sched dccm 0x%llx: %u B loaded + verified\n",
               (unsigned long long) scal_init_dccm_block(sched_core), (uint32_t) sched.dccm.size());
    }
    if (!scal_init_load_dccm(fd, tpc_core, eng, true, &err)) {
        printf("[FWL FAIL] tpc dccm (0x%llx): %s\n",
               (unsigned long long) scal_init_dccm_block(tpc_core), err.c_str());
        rc = 1;
    } else {
        printf("[FWL PASS] tpc dccm 0x%llx: %u B loaded + verified\n",
               (unsigned long long) scal_init_dccm_block(tpc_core), (uint32_t) eng.dccm.size());
    }

    printf("[FWL INFO] next (M3): FW config through the AUX scratchpads + core RUN; a "
           "readback mismatch here means the DCCM is not plain host-writable and the "
           "msg_short copy program is required\n");
    hlthunk_close(fd);
    return rc;
}

// halt `core`, submit scal's resetQMANs() program on `qid` and wait for it.
// Shared by the §H4 rungs: nothing runs on a QMAN before this.
bool bringup_reset_qman(hlthunk_session & s, uint32_t qid, const char * tag) {
    const uint32_t cpu  = gaudi2_queue_to_arc_cpu(qid);
    const bool     pdma = qid == gaudi2_pdma_qid(0) || qid == gaudi2_pdma_qid(1);
    std::string    err;
    const uint32_t cores[1] = { cpu };
    if (!scal_init_halt_cores(s.fd(), cores, 1, &err)) {
        printf("[%s FAIL] halt core %u: %s\n", tag, cpu, err.c_str());
        return false;
    }
    const qman_reset_program prog = build_qman_reset_program(pdma);
    if (prog.size == 0) {
        printf("[%s FAIL] reset program build\n", tag);
        return false;
    }
    hlthunk_session::cb_buffer cb;
    if (!s.alloc_cb(cb, prog.size)) {
        printf("[%s FAIL] cb alloc\n", tag);
        return false;
    }
    memcpy(cb.host, prog.bytes, prog.size);
    const uint64_t seq = s.submit(cb, prog.size, qid);
    uint32_t       status = 0xFFFF;
    const bool     ok     = seq != 0 && s.wait(seq, g_timeout_us, &status);
    s.free_cb(cb);
    printf("[%s %s] qid %u (arc %u) reset\n", tag, ok ? "INFO" : "FAIL", qid, cpu);
    return ok;
}

// fw_hbm — H4 M3(a): place each image's 256 KB HBM section in ARC-reachable
// device memory and verify it by device->host readback.
int rung_fw_hbm() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[FWH FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[FWH FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    // bring-up runs before the firmware exists, so it must use the plain
    // user-CB path (the envelope and the ccb ring both need running FW)
    setenv("GAUDI_SUBMIT", "legacy", 1);

    if (!bringup_reset_qman(s, s.launch_qid(), "FWH") || !bringup_reset_qman(s, s.copy_qid(), "FWH")) {
        hlthunk_close(fd);
        return 1;
    }

    const std::string dir = g_fw_dir.empty() ? "/opt/habanalabs/engines_fw" : g_fw_dir;
    fw_image          sched;
    fw_image          eng;
    std::string       err;
    if (!scal_init_load_fw_image(dir + "/sched_cmpt_media.bin", sched, &err) ||
        !scal_init_load_fw_image(dir + "/eng_tpc_cmpt.bin", eng, &err)) {
        printf("[FWH FAIL] image parse: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }

    int rc = 0;
    hbm_pool pool;
    if (!scal_init_alloc_hbm_pool(fd, pool, &err)) {
        printf("[FWH FAIL] hbm pool: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    printf("[FWH INFO] hbm pool: %u B at dev 0x%llx (slot0 core 0x%08x, %u slots)\n", pool.size,
           (unsigned long long) pool.device_va, pool.core_addr, HBM_POOL_SLOTS);

    // schedulers occupy core index 0, dcore0/tpc0 is core index 6 (scal's
    // hbm0_offset = coreIdx * 256KB, so the slot is part of the contract)
    const fw_image * images[2] = { &sched, &eng };
    const char *     names[2]  = { "sched", "eng" };
    const uint32_t   cores[2]  = { CPU_ID_SCHED_ARC0, CPU_ID_TPC_QMAN_ARC0 };
    for (int i = 0; i < 2; i++) {
        const uint64_t slot_va = pool.device_va + (uint64_t) cores[i] * HBM_SLOT_BYTES;
        if (!scal_init_write_hbm(fd, pool, cores[i], *images[i], &err)) {
            printf("[FWH FAIL] %s: %s\n", names[i], err.c_str());
            rc = 1;
            continue;
        }
        printf("[FWH INFO] %s hbm: %u B -> slot %u (core 0x%08x)\n", names[i], (uint32_t) images[i]->hbm.size(),
               cores[i], scal_init_slot_core_addr(pool, cores[i]));

        // read it back with the same fence-free path and compare
        std::vector<uint8_t> back(images[i]->hbm.size(), 0);
        if (!scal_init_read_back(fd, back.data(), slot_va, (uint32_t) back.size(), &err)) {
            printf("[FWH FAIL] %s hbm readback: %s\n", names[i], err.c_str());
            rc = 1;
        } else if (memcmp(back.data(), images[i]->hbm.data(), back.size()) != 0) {
            printf("[FWH FAIL] %s hbm readback mismatch\n", names[i]);
            rc = 1;
        } else {
            printf("[FWH PASS] %s hbm verified (%u B)\n", names[i], (uint32_t) back.size());
        }
    }

    scal_init_release_hbm(fd, pool);
    printf("[FWH INFO] next (M3b): fill scheduler_config_t/engine_config_t, write the AUX "
           "scratchpads by QMAN msg_short, RUN the cores, then the canary\n");
    hlthunk_close(fd);
    return rc;
}

// Diagnostic for a failed HBM copy: submit the same LIN_DMA ourselves and
// report each stage (host map, submit, wait) so the failing layer is obvious.
void bringup_copy_probe(hlthunk_session & s, uint64_t dst_va, const void * src, uint32_t size) {
    const uint64_t src_va = hlthunk_host_memory_map(s.fd(), const_cast<void *>(src), 0, size);
    printf("[FWH DIAG] host map src: 0x%llx (%u B)\n", (unsigned long long) src_va, size);
    if (src_va == 0) {
        return;
    }

    for (int use_fence = 1; use_fence >= 0; use_fence--) {
        cb::builder b;
        b.lin_dma(src_va, dst_va, size, cb::barrier::eng);
        if (use_fence) {
            b.fence(0, 1, 1);
        }
        hlthunk_session::cb_buffer cb;
        if (!s.alloc_cb(cb, b.bytes().size())) {
            printf("[FWH DIAG] fence=%d: cb alloc failed\n", use_fence);
            continue;
        }
        memcpy(cb.host, b.bytes().data(), b.bytes().size());
        const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), s.copy_qid());
        uint32_t       status = 0xFFFF;
        const bool     ok = seq != 0 && s.wait(seq, 3ull * 1000 * 1000, &status);
        printf("[FWH DIAG] fence=%d: seq %llu, wait %s, status %u\n", use_fence, (unsigned long long) seq,
               ok ? "OK" : "TIMEOUT", status);
        s.free_cb(cb);
        if (ok) {
            break;
        }
    }
    hlthunk_memory_unmap(s.fd(), src_va);
}

// fw_config_eng — H4 M3b (engine half): hand the TPC0 engine ARC its config
// through the AUX scratchpads, take it out of halt, and read its register
// window. Success = the engine FW is running (heartbeat at DCCM+0x4).
int rung_fw_config_eng() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[FWC FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[FWC FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);

    // fw_bringup and fw_sm_config both enter debug mode before touching the
    // device; this rung never did. scal's API trace (2026-11-08 capture) is
    // dominated by open_control() calls - it drives the privileged control
    // node - and the engine FW's local-window write (0x1000007ffca00000) is
    // refused by our context. GAUDI_M3B_NO_DEBUG=1 keeps it off as the control.
    const bool dbg = !env_flag("GAUDI_M3B_NO_DEBUG");
    if (dbg && !gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[FWC FAIL] debug mode enter\n");
        hlthunk_close(fd);
        return 1;
    }

    // scal's context block set — the same prerequisite fw_bringup learned in
    // oracle-notes §22 and never shared with this rung. Device-side writes the
    // FW makes in pre-init (its dcore's SM OBJS/GLBL) resolve in *this* user
    // context, so without these mappings the first one is a decode error:
    // PCIE_ADDR_DEC_ERR ~5 ms after RUN, on every engine of every dcore, which
    // is exactly the wall §17.1 recorded as "every engine FW needs something we
    // do not provide". GAUDI_FW_CTX_MAP=0 skips it as the control.
    if (env_flag_default_on("GAUDI_FW_CTX_MAP")) {
        std::string ctx_err;
        if (!scal_init_map_context(fd, &ctx_err)) {
            printf("[FWC-CTX FAIL] %s\n", ctx_err.c_str());
            hlthunk_close(fd);
            return 1;
        }
        printf("[FWC-CTX PASS] scheduler DCCM+AUX, SM OBJS/GLBL mapped (scal's set)\n");
    }

    // ARC) fails hlthunk_get_hw_block in the real path while the driver does
    // whitelist it, so compare it against cores that work.
    if (env_flag("GAUDI_M3B_DCCM_PROBE")) {
        static const uint32_t probe_cores[] = { 6, 31, 32, 4, 5, 41 };  // 6 = dcore0/TPC0 (works)
        for (uint32_t c : probe_cores) {
            const uint64_t blk = scal_init_dccm_block(c);
            uint32_t       size   = 0;
            uint64_t       handle = 0;
            const int      rc     = hlthunk_get_hw_block(fd, blk, &size, &handle);
            printf("[FWC DCCM] core %2u block 0x%llx rc=%d size=0x%x handle=0x%llx\n", c,
                   (unsigned long long) blk, rc, size, (unsigned long long) handle);
        }
    }

    // M3b targets: each core's own qman and its own FW image
    // (scal_data_gaudi2.h + configs/gaudi2/default.json). GAUDI_M3B_CORE picks
    // one; 41 is the non-compute control (no TPC NOP kernel involved).
    struct m3b_target {
        uint32_t     core;
        uint32_t     qid;
        const char * image;
    };
    static const m3b_target k_targets[] = {
        { CPU_ID_TPC_QMAN_ARC0, 20, "eng_tpc_cmpt.bin" },  // DCORE0_TPC0, compute
        { 41,                   0,  "eng_pdma_rx.bin"  },   // DCORE0_PDMA0, non-compute
        // DCORE0_MME_0: the MME's own completion firmware (scal configs
        // gaudi2/default.json: "mme" -> eng_mme_cmpt on DCORE0_MME_0/DCORE2_MME_0).
        // No rung has ever loaded it, which is the shape of the qm_idle result:
        // nullDesc retires, real engine work leaves qm_idle low forever.
        { CPU_ID_MME_QMAN_ARC0, 16, "eng_mme_cmpt.bin" },   // DCORE0_MME_0
        // dcore1-3 controls. Every target above is dcore0, and the driver's
        // user_mapped_blocks_init exposes only dcored 1-3's sync manager
        // (`for (i = 1; i < NUM_OF_DCORES; ++i)`, gaudi2.c:3969), which is why
        // every dcore0 engine FW has died in pre-init since oracle-notes §17.1.
        // A plain dcore1 TPC is the cheapest test of "the wall is the dcore,
        // not the engine".
        { 12,                   60, "eng_tpc_cmpt.bin" },   // DCORE1_TPC0
        { CPU_ID_MME_QMAN_ARC1, 92, "eng_mme_cmpt.bin" },   // DCORE2_MME_0
    };
    uint32_t want = CPU_ID_TPC_QMAN_ARC0;
    if (const char * cv = getenv("GAUDI_M3B_CORE"); cv != nullptr && cv[0] != '\0') {
        want = (uint32_t) strtoul(cv, nullptr, 0);
    }
    const m3b_target * tgt = nullptr;
    for (const auto & t : k_targets) {
        if (t.core == want) {
            tgt = &t;
            break;
        }
    }
    if (tgt == nullptr) {
        printf("[FWC FAIL] unsupported core %u (targets: 6, 41, 31, 12, 32)\n", want);
        hlthunk_close(fd);
        return 1;
    }
    const uint32_t qid  = tgt->qid;
    const uint32_t core = tgt->core;

    // The core AUX block is NOT probeable: hlthunk_get_hw_block on
    // 0x1000007ffc208000 returns -22 AND faults the device
    // ('Invalid block address' + PCIE_ADDR_DEC_ERR + reset, 2026-11-08).
    // Do not add an AUX probe here. RUN_HALT_ACK (AUX+0x104) is only
    // reachable through HL_DEBUG_OP_READBLOCK.
    if (!bringup_reset_qman(s, qid, "FWC")) {
        hlthunk_close(fd);
        return 1;
    }

    const std::string dir = g_fw_dir.empty() ? "/opt/habanalabs/engines_fw" : g_fw_dir;

    // GAUDI_M3B_DCCM_WALK=1: write a walking pattern across the whole mapped DCCM
    // window and read it back bank by bank. The generic loader verifies a full 32 KB
    // on a TPC QMAN ARC but reads zero past byte 8264 on the MME QMAN ARC, so the
    // question is whether 8 KB is a hard window boundary or the write stopped.
    if (env_flag("GAUDI_M3B_DCCM_WALK")) {
        const uint64_t blk = scal_init_dccm_block(core);
        uint32_t       size = 0;
        uint64_t       handle = 0;
        if (hlthunk_get_hw_block(fd, blk, &size, &handle) == 0 && handle != 0) {
            void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
            if (p != MAP_FAILED) {
                uint8_t * b = static_cast<uint8_t *>(p);
                std::string werr;
                scal_init_halt_cores(fd, &core, 1, &werr);  // don't let the FW scribble back
                for (uint32_t off = 0; off + 4 <= size; off += 4) {
                    const uint32_t v = 0xA5A50000u | (off & 0xFFFFu);
                    memcpy(b + off, &v, 4);
                }
                // re-map before reading back: a same-mapping read can be served by the
                // CPU's write-combining buffers, which would fake a pass
                munmap(p, size);
                p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
                if (p == MAP_FAILED) {
                    printf("[FWC WALK] re-map failed\n");
                } else {
                b = static_cast<uint8_t *>(p);
                uint32_t first_bad = ~0u;
                for (uint32_t bank = 0; bank < size; bank += 0x1000u) {
                    uint32_t ok = 0, n = 0;
                    for (uint32_t off = bank; off < bank + 0x1000u && off + 4 <= size; off += 4) {
                        uint32_t v = 0;
                        memcpy(&v, b + off, 4);
                        n++;
                        if (v == (0xA5A50000u | (off & 0xFFFFu))) {
                            ok++;
                        } else if (first_bad == ~0u) {
                            first_bad = off;
                        }
                    }
                    printf("[FWC WALK] core %u bank 0x%04x: %u/%u match\n", core, bank, ok, n);
                }
                if (first_bad != ~0u) {
                    printf("[FWC WALK] first mismatch at 0x%x\n", first_bad);
                }
                munmap(p, size);
                }
            }
        }
    }
    fw_image          eng;
    std::string       err;
    if (!scal_init_load_fw_image(dir + "/" + tgt->image, eng, &err)) {
        printf("[FWC FAIL] engine image: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }

    // halt + DCCM image + HBM slot + config struct in the pool
    const uint32_t cores[1] = { core };
    // The MME QMAN ARCs expose DCCM as two 32 KB halves behind a window
    // select; the generic loader writes through the first half only and its
    // readback fails just past 8 KB on core 31 (measured). Use the MME loader,
    // which drives MME_ARC_UPPER_DCCM_EN the way scal's LoadFWDccm does.
    // GAUDI_M3B_NOVERIFY=1 loads without the readback: on the MME QMAN ARC the
    // generic write path verifies through the first 8 KB and then reads zero,
    // which is either a write failure or only a read/window artifact - the
    // no-verify arm separates those without a second mechanism.
    const bool is_mme_core = (core == CPU_ID_MME_QMAN_ARC0 || core == CPU_ID_MME_QMAN_ARC1);
    const bool verify_dccm = !env_flag("GAUDI_M3B_NOVERIFY");
    // GAUDI_M3B_CFG_ONLY=1: submit the config program to an engine core the
    // driver already runs, with no halt, no DCCM load and no host RUN.
    // libSynapse.so does not reference hlthunk_engines_command at all (0 symbol
    // hits; hlthunk_command_submission and hlthunk_debug are both there), so
    // scal never starts an engine core the way this rung does - it only submits
    // work. The FW images are loaded by the driver at boot from
    // /opt/habanalabs/engines_fw, which is the same directory we reload them
    // from. If that is right, the halt+reload+RUN sequence is what kills them.
    const bool cfg_only = env_flag("GAUDI_M3B_CFG_ONLY");
    // GAUDI_M3B_SCAL_DCCM=1 takes scal's LoadFWDccm transcription instead of
    // either of our loaders (see scal_init_load_dccm_scal).
    const bool scal_dccm = env_flag("GAUDI_M3B_SCAL_DCCM");
    if (!cfg_only &&
        (!scal_init_halt_cores(fd, cores, 1, &err) ||
         !(scal_dccm ? scal_init_load_dccm_scal(fd, core, qid, eng, /*upper_cp=*/true, &err)
                     : (is_mme_core && !env_flag("GAUDI_M3B_GENERIC_DCCM"))
                           ? scal_init_load_dccm_mme(fd, core, qid, eng, &err)
                           : scal_init_load_dccm(fd, core, eng, verify_dccm, &err)))) {
        printf("[FWC FAIL] dccm: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    if (cfg_only) {
        printf("[FWC INFO] cfg-only: core %u left as the driver runs it (no halt, no DCCM load, no RUN)\n",
               core);
        // If the driver already runs these engines, the ARC register window is
        // readable and eng_type/heartbeat are live. That is the whole claim:
        // the FW images come from the same /opt/habanalabs/engines_fw the
        // driver booted them from.
        uint32_t regs[12] = {};
        if (scal_init_read_dccm(fd, core, 0, regs, sizeof(regs), &err)) {
            printf("[FWC LIVE] core %u as-found: canary=0x%08x hb=%u eng_type=%u assert=0x%x "
                   "exc=0x%x\n",
                   core, regs[0], regs[1], regs[2], regs[4], regs[5]);
        } else {
            printf("[FWC LIVE] core %u DCCM not readable as-found: %s\n", core, err.c_str());
        }
    }
    if (const char * dp = getenv("GAUDI_DUMP_DCCM"); dp != nullptr && dp[0] != '\0') {
        // diagnostics: dump the loaded DCCM so it can be diffed byte-for-byte
        // against scal's (the oracle dumps it at HL_ENGINE_CORE_RUN)
        std::vector<uint8_t> buf(32768);
        if (scal_init_read_dccm(fd, core, 0, buf.data(), (uint32_t) buf.size(), &err)) {
            if (FILE * f = fopen(dp, "wb")) {
                fwrite(buf.data(), 1, buf.size(), f);
                fclose(f);
                printf("[FWC INFO] dccm dumped to %s (%u B)\n", dp, (uint32_t) buf.size());
            }
        }
    }
    hbm_pool pool;
    if (!scal_init_alloc_hbm_pool(fd, pool, &err)) {
        printf("[FWC FAIL] hbm pool: %s\n", err.c_str());
        hlthunk_close(fd);
        return 1;
    }
    // scal's warmupHbmTlb (scal_init_gaudi2.cpp:414, default ON before
    // loadFWImage): a device-side memset DMA so pages the host wrote through
    // the BAR window carry committed/warm device-side TLB entries before an
    // ARC fetches code from them. scal walks the whole HBM in 2 GB chunks on
    // PDMA_1_0; the pool (12 MB) is the part our cores fetch from. Must run
    // BEFORE the images are written - it zeros what it touches.
    if (!env_flag("GAUDI_FW_NO_TLB_WARMUP")) {
        const uint32_t warm_qid = gaudi2_pdma_qid(1);  // GAUDI2_QUEUE_ID_PDMA_1_0
        if (!bringup_reset_qman(s, warm_qid, "FWC-WARM")) {
            scal_init_release_hbm(fd, pool);
            hlthunk_close(fd);
            return 1;
        }
        hlthunk_session::cb_buffer wcb;
        cb::builder               w;
        w.lin_dma_memset(pool.device_va, HBM_POOL_SLOTS * HBM_SLOT_BYTES, cb::barrier::eng);
        uint32_t    wstatus = 0xFFFF;
        const bool  wok     = w.bytes().size() > 0 && s.alloc_cb(wcb, (uint32_t) w.bytes().size());
        const uint64_t wseq = wok ? (memcpy(wcb.host, w.bytes().data(), w.bytes().size()),
                                      s.submit(wcb, (uint32_t) w.bytes().size(), warm_qid)) : 0;
        const bool wdone = wseq != 0 && s.wait(wseq, g_timeout_us, &wstatus);
        if (wok) {
            s.free_cb(wcb);
        }
        printf("[FWC %s] hbm tlb warmup: memset %u B at 0x%llx on qid %u %s (status %u)\n",
               wdone ? "INFO" : "FAIL", HBM_POOL_SLOTS * HBM_SLOT_BYTES,
               (unsigned long long) pool.device_va, warm_qid, wdone ? "completed" : "did NOT complete",
               wstatus);
        if (!wdone) {
            scal_init_release_hbm(fd, pool);
            hlthunk_close(fd);
            return 1;
        }
    }
    if (!scal_init_write_hbm(fd, pool, core, eng, &err)) {
        printf("[FWC FAIL] hbm write: %s\n", err.c_str());
        scal_init_release_hbm(fd, pool);
        hlthunk_close(fd);
        return 1;
    }

    hlthunk_sync_manager_info sm{};
    if (hlthunk_get_sync_manager_info(fd, /*dcore*/ 0, &sm) != 0) {
        printf("[FWC FAIL] sync manager info\n");
        scal_init_release_hbm(fd, pool);
        hlthunk_close(fd);
        return 1;
    }

    fwcfg::engine_config cfg;
    engine_cfg_params    params;
    params.psoc_intr_addr = s.hw_ip().engine_core_interrupt_reg_addr;
    params.engine_index   = 0;
    params.group_size     = 1;
    params.asic_engines   = 1;
    params.sob_first      = sm.first_available_sync_object;
    params.mon_first      = sm.first_available_monitor;
    scal_init_fill_engine_config(cfg, params);

    // the config struct rides in a spare pool slot (7), so its ARC address is
    // in the same region as the images
    const uint32_t cfg_core_addr = scal_init_slot_core_addr(pool, 7);
    // SP2 must hold the size the FW checks against its own engine_config_t.
    // scal registers 0xFC = 252 B for every engine core (the scheduler half is
    // 0x50C = 1292 B, which our struct matches exactly), while our vendored
    // engine_config is 176 B — the box's header is a wider revision. Zero-pad
    // to scal's size; GAUDI_SCAL_CFG_SIZE overrides while the field layout
    // beyond our 176 bytes is being pinned down (oracle-notes §16).
    size_t cfg_bytes = sizeof(cfg);
    if (const char * v = getenv("GAUDI_SCAL_CFG_SIZE"); v != nullptr && v[0] != '\0') {
        // compose forwards the knob even when unset — an empty value must fall
        // through to scal's observed size, not to strtoul("") == 0
        const unsigned long n = strtoul(v, nullptr, 0);
        if (n != 0 && n <= 4096) {
            cfg_bytes = n;
        }
    } else if (cfg_bytes < SCAL_ENGINE_CONFIG_BYTES) {
        cfg_bytes = SCAL_ENGINE_CONFIG_BYTES;
    }
    std::vector<uint8_t> cfg_blob(cfg_bytes, 0);
    memcpy(cfg_blob.data(), &cfg, sizeof(cfg) < cfg_bytes ? sizeof(cfg) : cfg_bytes);
    if (const char * r = getenv("GAUDI_SCAL_CFG_REF"); r != nullptr && r[0] != '\0' && strcmp(r, "0") != 0) {
        // probe: scal's own captured engine config, byte for byte (oracle-notes
        // §17). Discriminates "our config struct is wrong" from "something else
        // about the FW bring-up is wrong".
        if (!scal_init_fill_engine_config_ref(cfg_blob.data(), (uint32_t) cfg_blob.size(), core)) {
            printf("[FWC FAIL] reference config needs %u B (have %u)\n", SCAL_ENGINE_CONFIG_BYTES,
                   (uint32_t) cfg_blob.size());
            scal_init_release_hbm(fd, pool);
            hlthunk_close(fd);
            return 1;
        }
        printf("[FWC INFO] using scal's captured engine config (oracle-notes §17)\n");
    }
    fw_image       cfg_img;
    cfg_img.hbm.assign(cfg_blob.begin(), cfg_blob.end());
    if (!scal_init_write_hbm(fd, pool, 7, cfg_img, &err)) {
        printf("[FWC FAIL] config write: %s\n", err.c_str());
        scal_init_release_hbm(fd, pool);
        hlthunk_close(fd);
        return 1;
    }
    printf("[FWC INFO] engine cfg %u B (our struct %u B) at core 0x%08x (sob %u, mon %u, "
           "psoc_intr 0x%llx)\n",
           (uint32_t) cfg_blob.size(), (uint32_t) sizeof(cfg), cfg_core_addr, params.sob_first,
           params.mon_first, (unsigned long long) params.psoc_intr_addr);

    // One completion queue for this dcore, pointed at a counter buffer we own
    // (pool slot 46): the engine FW bumps the CQ counter when work completes, so
    // the CQ has to point at real memory before the core is RUN.
    //
    // SM writes go out over the LBW fabric, which scal only drives from a QMAN
    // of the *same dcore* (its configureCQs programs run on dcore1 qids for
    // dcore1's SM), so this rides qid 20 rather than the target's own qid —
    // from qid 0 (PDMA, a global QMAN) the same program never retired.
    //
    // GAUDI_M3B_SKIP_CQ=1 skips it: on the MME QMAN target this program does not
    // complete (measured, status 65535) and it otherwise gates the RUN.
    if (!env_flag("GAUDI_M3B_SKIP_CQ")) {
        // Which SM global block and which QMAN submits it are both knobs: the
        // capture only ever shows scal writing dcore1-3's SM globals, and always
        // from a QMAN of the same dcore, so the two axes have to be separated.
        uint32_t cq_dcore = 0;
        uint32_t sm_qid   = 20;  // dcore0/tpc0
        if (const char * d = getenv("GAUDI_CQ_DCORE"); d != nullptr && d[0] != '\0') {
            cq_dcore = (uint32_t) strtoul(d, nullptr, 0);
        }
        if (const char * q = getenv("GAUDI_CQ_QID"); q != nullptr && q[0] != '\0') {
            sm_qid = (uint32_t) strtoul(q, nullptr, 0);
        }
        const uint64_t        ctr_va  = pool.device_va + (uint64_t) 46 * HBM_SLOT_BYTES;
        // scal configures one CQ per completion group; 24 covers what the
        // capture shows for a dcore, all pointing into our own counter buffer
        const bringup_program cq_prog = smsync::build_cq_program(cq_dcore, 0 /*first*/, 24 /*count*/, ctr_va);
        hlthunk_session::cb_buffer cb;
        if (!bringup_reset_qman(s, sm_qid, "FWC-CQ") || cq_prog.size == 0 ||
            !s.alloc_cb(cb, cq_prog.size)) {
            printf("[FWC FAIL] cq program: setup\n");
            scal_init_release_hbm(fd, pool);
            hlthunk_close(fd);
            return 1;
        }
        memcpy(cb.host, cq_prog.bytes, cq_prog.size);
        const uint64_t seq    = s.submit(cb, cq_prog.size, sm_qid);
        uint32_t       status = 0xFFFF;
        const bool     ok     = seq != 0 && s.wait(seq, g_timeout_us, &status);
        printf("[FWC %s] cq0 (sm dcore %u, qid %u) -> counter 0x%llx (%u B) %s (status %u)\n",
               ok ? "INFO" : "FAIL", cq_dcore, sm_qid, (unsigned long long) ctr_va, cq_prog.size,
               ok ? "completed" : "did NOT complete", status);
        s.free_cb(cb);
        if (!ok) {
            scal_init_release_hbm(fd, pool);
            hlthunk_close(fd);
            return 1;
        }
    }

    core_config cc;
    cc.core_id       = core;
    cc.dccm_block    = scal_init_dccm_block(core);
    cc.config_addr   = cfg_core_addr;
    cc.config_size   = (uint32_t) cfg_blob.size();
    cc.hbm_base_va   = pool.device_va;
    cc.hbm_offset    = core * HBM_SLOT_BYTES;
    cc.qman_dccm     = QMAN_LOCAL_ADDRESS;  // co-located QMAN
    cc.local         = !env_flag("GAUDI_FW_NOLOCAL");
    uint64_t host_aperture = 0;
    if (!scal_init_host_aperture_for(fd, &host_aperture, &err)) {
        printf("[FWC FAIL] %s\n", err.c_str());
        scal_init_release_hbm(fd, pool);
        hlthunk_close(fd);
        return 1;
    }
    cc.pci_region_va = host_aperture;  // our host aperture, not scal's
    // GAUDI_M3B_PCI_SCAL=1 keeps scal's captured PCI region (0xfff07800/9)
    // instead. Our program is byte-identical to scal's captured qid-92 program
    // except this field and two allocation-dependent ones, and the engine fault
    // is a host-access error, so this is the one difference worth A/B.
    if (env_flag("GAUDI_M3B_PCI_SCAL")) {
        cc.pci_region_va = AUX_PCI_REGION_DEFAULT;
        printf("[FWC INFO] PCI region: scal's constant 0x%llx (probe)\n",
               (unsigned long long) cc.pci_region_va);
    }
    if (const char * st = getenv("GAUDI_SCAL_CFG_STAGES"); st != nullptr && st[0] != '\0') {
        // bisect knob; compose forwards the var even when unset, so an empty
        // value must not mean "no stages at all" (strtoul("") == 0)
        cc.stages = (uint32_t) strtoul(st, nullptr, 0);
    }

    const bringup_program prog = scal_init_build_config_program(cc);
    // GAUDI_SCAL_AUX_VIA=1: deliver the AUX writes (ARC_NUM, the HBM0 window,
    // SP0-SP2) as msg_longs from a PDMA qid to the GLOBAL AUX address - the
    // vendor's own bring-up shape (hlthunk_tests_gaudi2.c gaudi2_arc_set_config
    // submits exactly this from hltests_get_dma_down_qid). Rationale: our
    // msg_short path through the engine QMAN completes but has never been
    // verifiable, and msg_long to the global AUX *from the MME QMAN itself*
    // faults with a CP AXI LBW error - the initiator is the difference.
    if (getenv("GAUDI_SCAL_AUX_VIA") != nullptr &&
        strcmp(getenv("GAUDI_SCAL_AUX_VIA"), "1") == 0) {
        const uint64_t aux_glob = scal_init_dccm_block(core) + 0x8000;
        uint64_t       hbm0     = cc.hbm_base_va;
        if (const char * v = getenv("GAUDI_SCAL_HBM0_BASE"); v != nullptr && v[0] != '\0') {
            hbm0 = strtoull(v, nullptr, 0);
        }
        const uint32_t aux_qid = gaudi2_pdma_qid(0);
        cb::builder   ab;
        ab.msg_long(aux_glob + 0x114, cc.core_id, cb::barrier::msg);                 // ARC_NUM
        ab.msg_long(aux_glob + 0x154, (uint32_t) (hbm0 >> 32), cb::barrier::msg);    // HBM0_MSB
        ab.msg_long(aux_glob + 0x150, (uint32_t) ((hbm0 & 0xFFFFFFFFull) >> 28),
                    cb::barrier::msg);                                               // HBM0_LSB
        ab.msg_long(aux_glob + 0x170, cc.hbm_offset, cb::barrier::msg);              // HBM0_OFFSET
        ab.msg_long(aux_glob + 0x300, scal_init_fence_sp_value(cc), cb::barrier::msg);  // SP0
        ab.msg_long(aux_glob + 0x304, cc.config_addr, cb::barrier::msg);             // SP1
        ab.msg_long(aux_glob + 0x308, cc.config_size, cb::barrier::msg);             // SP2
        if (!bringup_reset_qman(s, aux_qid, "FWC-AUX")) {
            scal_init_release_hbm(fd, pool);
            hlthunk_close(fd);
            return 1;
        }
        hlthunk_session::cb_buffer acb;
        uint32_t                   astatus = 0xFFFF;
        const bool                 aok     = ab.bytes().size() > 0 && s.alloc_cb(acb, (uint32_t) ab.bytes().size());
        const uint64_t             aseq    = aok ? (memcpy(acb.host, ab.bytes().data(), ab.bytes().size()),
                                         s.submit(acb, (uint32_t) ab.bytes().size(), aux_qid)) : 0;
        const bool adone = aseq != 0 && s.wait(aseq, g_timeout_us, &astatus);
        if (aok) {
            s.free_cb(acb);
        }
        printf("[FWC %s] aux-via-pdma: %u B of msg_long to 0x%llx on qid %u %s (status %u)\n",
               adone ? "INFO" : "FAIL", (uint32_t) ab.bytes().size(), (unsigned long long) aux_glob, aux_qid,
               adone ? "completed" : "did NOT complete", astatus);
        if (!adone) {
            scal_init_release_hbm(fd, pool);
            hlthunk_close(fd);
            return 1;
        }
    }
    if (const char * cp = getenv("GAUDI_M3B_DUMP_CFG"); cp != nullptr && cp[0] != '\0') {
        // byte-for-byte comparison against scal's captured program for the same
        // queue (hl_dump_submit.c capture, 2026-11-08)
        if (FILE * f = fopen(cp, "wb")) {
            fwrite(prog.bytes, 1, prog.size, f);
            fclose(f);
            printf("[FWC INFO] config program dumped to %s (%u B)\n", cp, prog.size);
        }
    }
    printf("[FWC INFO] config program %u B (aux 0x%llx, SP0 0x%08x)\n", prog.size,
           (unsigned long long) scal_init_aux_addr(cc), scal_init_fence_sp_value(cc));

    int rc = 0;
    // scal submits the config program CpDma-fetched (dump-confirmed): the CB is
    // a single 16-byte CpDma packet and the whole program — base2/base3, fence,
    // aux writes, scratchpads — sits at cb+128 in the same mapped buffer
    // (scal_qman_gaudi2.cpp submitQmanWkld). GAUDI_SCAL_CFG_SUBMIT=inline runs
    // it straight from the CB instead (the form that stalled on the card).
    const bool inline_cb = getenv("GAUDI_SCAL_CFG_SUBMIT") != nullptr &&
                           strcmp(getenv("GAUDI_SCAL_CFG_SUBMIT"), "inline") == 0;
    if (prog.size == 0) {
        printf("[FWC FAIL] cb alloc\n");
        rc = 1;
    } else if (inline_cb) {
        hlthunk_session::cb_buffer cb;
        if (!s.alloc_cb(cb, prog.size)) {
            printf("[FWC FAIL] cb alloc (inline)\n");
            rc = 1;
        } else {
            memcpy(cb.host, prog.bytes, prog.size);
            const uint64_t seq    = s.submit(cb, prog.size, qid);
            uint32_t       status = 0xFFFF;
            const bool     ok = seq != 0 && s.wait(seq, g_timeout_us, &status);
            printf("[FWC %s] config program (inline %u B) %s (status %u)\n", ok ? "INFO" : "FAIL",
                   prog.size, ok ? "completed" : "did NOT complete", status);
            s.free_cb(cb);
            rc = ok ? 0 : 1;
        }
    } else {
        hlthunk_session::cb_buffer cb;
        if (!s.alloc_cb(cb, 128 + prog.size)) {
            printf("[FWC FAIL] cb alloc (cpdma)\n");
            rc = 1;
        } else {
            memset(cb.host, 0, 128 + prog.size);
            cb::builder w;
            w.cp_dma(cb.device_va + 128, prog.size, cb::barrier::none);
            memcpy(cb.host, w.bytes().data(), w.bytes().size());
            memcpy((uint8_t *) cb.host + 128, prog.bytes, prog.size);
            const uint32_t wrapper_size = (uint32_t) w.bytes().size();

            const uint64_t seq    = s.submit(cb, wrapper_size, qid);
            uint32_t       status = 0xFFFF;
            const bool     ok = seq != 0 && s.wait(seq, g_timeout_us, &status);
            printf("[FWC %s] config program (CpDma wrapper %u B, program %u B on qid %u) %s "
                   "(status %u)\n",
                   ok ? "INFO" : "FAIL", wrapper_size, prog.size, qid,
                   ok ? "completed" : "did NOT complete", status);
            s.free_cb(cb);
            rc = ok ? 0 : 1;
        }
    }

    // only the full program defines a coherent state for the ARC; a partial
    // bisect stage is a QMAN-submission test, not a boot attempt.
    // GAUDI_M3B_FORCE_RUN=1 runs the core anyway — the probe for "does the FW
    // die on its own, independent of what our config program wrote?".
    const bool force_run = getenv("GAUDI_M3B_FORCE_RUN") != nullptr &&
                           getenv("GAUDI_M3B_FORCE_RUN")[0] != '\0' &&
                           strcmp(getenv("GAUDI_M3B_FORCE_RUN"), "0") != 0;
    // GAUDI_M3B_AUX_READBACK=1: verify the config program's AUX writes actually
    // landed, through the same BAR-window mapping read_dccm uses (AUX =
    // DCCM+0x8000). Every other verification path faults the device on this
    // build: msg_long to the global AUX address and debugfs reads of internal
    // addresses both raise PCIE_ADDR_DEC_ERR (event 412).
    if (rc == 0 && env_flag("GAUDI_M3B_AUX_READBACK")) {
        // The DCCM block mapping stops at 32 KB (AUX at +0x8000 is out of
        // bounds - measured). Try the AUX block directly: map_context proves
        // the MME-slave AUX blocks map fine via get_hw_block, so the engine
        // ARC's AUX (same class) may too - the TPC ARC AUX refusal does not
        // generalise.
        const uint64_t aux_blk = scal_init_dccm_block(core) + 0x8000;
        uint32_t      blk_size = 0;
        uint64_t      handle   = 0;
        if (hlthunk_get_hw_block(fd, aux_blk, &blk_size, &handle) != 0 || handle == 0 || blk_size == 0) {
            printf("[FWC AUX] core %u: get_hw_block(0x%llx) refused (size %u)\n", core,
                   (unsigned long long) aux_blk, blk_size);
        } else {
            void * p = mmap(nullptr, blk_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
            if (p == MAP_FAILED) {
                printf("[FWC AUX] core %u: aux mmap failed (size 0x%x)\n", core, blk_size);
            } else {
                struct aux_reg {
                    const char * name;
                    uint32_t     off;
                };
                static const aux_reg k_aux[] = {
                    { "RUN_HALT_REQ", 0x100 }, { "RUN_HALT_ACK", 0x104 },
                    { "HBM0_LSB", 0x150 },     { "HBM0_MSB", 0x154 },
                    { "HBM0_OFFSET", 0x170 },  { "ARC_NUM", 0x114 },
                    { "SP0", 0x300 },          { "SP1", 0x304 },
                    { "SP2", 0x308 },          { "SP3", 0x30c },
                };
                for (const auto & r : k_aux) {
                    if (r.off + 4 <= blk_size) {
                        printf("[FWC AUX] core %u %-14s = 0x%08x\n", core, r.name,
                               *(volatile uint32_t *) ((uint8_t *) p + r.off));
                    }
                }
                munmap(p, blk_size);
            }
        }
    }
    // GAUDI_M3B_HOLD=<sec>: park with the fd open after the config program so
    // host-side debugfs reads (addr/data32 on the AUX block) can verify the
    // AUX writes landed - the posted msg_shorts are otherwise never verified,
    // and the device resets once this process exits (measured).
    if (rc == 0) {
        if (const char * h = getenv("GAUDI_M3B_HOLD"); h != nullptr && h[0] != '\0') {
            const int hold_s = (int) strtol(h, nullptr, 0);
            printf("[FWC INFO] holding %d s for host-side AUX reads\n", hold_s);
            fflush(stdout);
            sleep(hold_s);
        }
    }
    bool ran_cores = false;
    if (rc == 0 && cfg_only) {
        printf("[FWC INFO] cfg-only: config program submitted, no host RUN\n");
        // the boot has to happen somewhere; if the config CS is what starts the
        // ARC, this read is non-zero where the as-found one was zero
        uint32_t regs[12] = {};
        if (scal_init_read_dccm(fd, core, 0, regs, sizeof(regs), &err)) {
            printf("[FWC LIVE2] core %u after config CS: canary=0x%08x hb=%u eng_type=%u "
                   "assert=0x%x exc=0x%x\n",
                   core, regs[0], regs[1], regs[2], regs[4], regs[5]);
        } else {
            printf("[FWC LIVE2] core %u DCCM unreadable after config CS: %s\n", core, err.c_str());
        }
    } else if (rc == 0 && cc.stages != CFG_STAGE_ALL && !force_run) {
        printf("[FWC INFO] partial stage 0x%x: core left halted\n", cc.stages);
    } else if (rc == 0) {
        if (!scal_init_run_cores(fd, cores, 1, &err)) {
            printf("[FWC FAIL] RUN: %s\n", err.c_str());
            rc = 1;
        } else {
            printf("[FWC INFO] core %u out of halt\n", core);
            ran_cores = true;
            // scal's runCores does CORE_RUN and then, on each core's own QMAN,
            // submits a bare Fence(0,1,1) (scal_rt.cpp:528-545,
            // addFencePacket). The packet waits for the ARC to raise the
            // counter, so it doubles as the boot handshake. We never did this
            // half. GAUDI_M3B_NO_RUN_FENCE=1 keeps it off as the control.
            if (!env_flag("GAUDI_M3B_NO_RUN_FENCE")) {
                hlthunk_session::cb_buffer fcb;
                cb::builder               fw;
                fw.fence(0, 1, 1, cb::barrier::none);
                if (s.alloc_cb(fcb, (uint32_t) fw.bytes().size())) {
                    memcpy(fcb.host, fw.bytes().data(), fw.bytes().size());
                    const uint64_t fseq   = s.submit(fcb, (uint32_t) fw.bytes().size(), qid);
                    uint32_t       fstat  = 0xFFFF;
                    const bool     fok    = fseq != 0 && s.wait(fseq, g_timeout_us, &fstat);
                    printf("[FWC %s] post-RUN fence(0,1,1) on qid %u %s (status %u)\n",
                           fok ? "INFO" : "FAIL", qid, fok ? "retired (ARC raised fence0)" : "did NOT retire",
                           fstat);
                    s.free_cb(fcb);
                }
            }
            // The completion FW only matters while it runs, so test it in THIS
            // process: chain straight into the multiply instead of tearing the
            // bring-up down first.
            if (ran_cores && env_flag("GAUDI_M3B_MME_MUL")) {
                printf("[FWC INFO] chaining the MME multiply on core %u (completion FW running)\n", core);
                g_fd_override = fd;  // same process, same context: the multiply must not reopen
                return rung_mme_hello_mul();
            }
        }
    }

    // Order matters, and the reference timeline (oracle-notes §17) is explicit:
    // after RUN the FW runs its *pre-init* and writes eng_type on its own; only
    // then does scal's activateEngines() write SCAL_INIT_COMPLETED into the
    // canary, and the heartbeat starts. Writing the canary immediately after
    // RUN is not harmless — the FW's pre-init clears it, so it never sees the
    // handshake.
    const bool fence_enabled = getenv("GAUDI_FW_FENCE") != nullptr &&
                               getenv("GAUDI_FW_FENCE")[0] != '\0' &&
                               strcmp(getenv("GAUDI_FW_FENCE"), "0") != 0;
    auto fence_probe = [&](const char * when, uint32_t timeout_us) -> int {
        hlthunk_session::cb_buffer cb;
        cb::builder               b;
        b.fence(0, 1, 1, cb::barrier::none);
        if (!s.alloc_cb(cb, (uint32_t) b.bytes().size())) {
            printf("[FWC FAIL] fence probe (%s): cb alloc\n", when);
            return 1;
        }
        memcpy(cb.host, b.bytes().data(), b.bytes().size());
        const uint64_t seq    = s.submit(cb, (uint32_t) b.bytes().size(), qid);
        uint32_t       status = 0xFFFF;
        const bool     ok     = seq != 0 && s.wait(seq, timeout_us, &status);
        printf("[FWC %s] %s: FW fence on qid %u %s (status %u)\n", ok ? "INFO" : "FAIL", when, qid,
               ok ? "retired — engine FW is executing" : "did NOT retire", status);
        s.free_cb(cb);
        return ok ? 0 : 1;
    };

    uint32_t regs[12] = {};
    uint32_t last[6]  = { ~0u, ~0u, ~0u, ~0u, ~0u, ~0u };
    auto     log_state = [&](const char * tag, unsigned us) {
        const uint32_t cur[6] = { regs[0], regs[1], regs[2], regs[3], regs[ENGINE_ARC_REG_ASSERT / 4],
                                  regs[ENGINE_ARC_REG_EXCEPTION / 4] };
        if (memcmp(cur, last, sizeof(cur)) != 0) {
            printf("[FWC INFO] %s t+%u.%03ums: canary=0x%08x hb=%u eng_type=%u assert=0x%x exc=0x%x\n", tag,
                   us / 1000, us % 1000, cur[0], cur[1], cur[2], cur[4], cur[5]);
            memcpy(last, cur, sizeof(cur));
        }
    };

    bool fw_alive = false;
    bool pre_init = false;
    if (rc == 0 && ran_cores) {
        // phase 1 — pre-init: the FW sets eng_type (1 = TPC) before any handshake
        // the MME core's DCCM cannot be read back on this driver, so the poll is
        // skippable - without it rc stays 1 and the fence probe never runs.
        if (!env_flag("GAUDI_M3B_SKIP_DCCM_POLL")) {
        // The device disappears within a few ms of RUN, so 5 ms polls never saw
        // the FW's own diagnosis. Read immediately, then at 200 us for the first
        // 5 ms, then at 5 ms. assert/exception is the firmware telling us why.
        unsigned elapsed_us = 0;
        for (unsigned i = 0; rc == 0 && i < 400; i++) {  // ~2 s
            if (i > 0) {
                const unsigned step_us = elapsed_us < 5000 ? 200u : 5000u;
                usleep(step_us);
                elapsed_us += step_us;
            }
            if (!scal_init_read_dccm(fd, core, 0, regs, sizeof(regs), &err)) {
                printf("[FWC FAIL] dccm read: %s\n", err.c_str());
                rc = 1;
                break;
            }
            log_state("pre-init", elapsed_us);
            if (regs[ENGINE_ARC_REG_ASSERT / 4] != 0 || regs[ENGINE_ARC_REG_EXCEPTION / 4] != 0) {
                printf("[FWC FAIL] FW faulted during pre-init (assert/exception set)\n");
                rc = 1;
                break;
            }
            if (regs[ENGINE_ARC_REG_ENG_TYPE / 4] != 0) {
                pre_init = true;
                break;
            }
        }
        }
        if (rc == 0 && !pre_init && !env_flag("GAUDI_M3B_SKIP_DCCM_POLL")) {
            printf("[FWC FAIL] FW never reached pre-init (eng_type still 0 after 2 s)\n");
            rc = 1;
        }
    }

    if (rc == 0 && ran_cores && fence_enabled) {
        if (fence_probe("pre-canary", 500 * 1000) == 0) {
            fw_alive = true;
        }
    }

    // phase 2 — the handshake scal activateEngines() performs
    if (rc == 0 && ran_cores) {
        const uint32_t canary = SCAL_INIT_COMPLETED;
        if (!scal_init_write_dccm(fd, core, ENGINE_ARC_REG_CANARY, &canary, sizeof(canary), &err)) {
            printf("[FWC FAIL] canary write: %s\n", err.c_str());
            rc = 1;
        } else {
            printf("[FWC INFO] canary 0x%08x written to core %u dccm+0x%x\n", canary, core,
                   ENGINE_ARC_REG_CANARY);
        }
    }

    // phase 3 — post-init: the heartbeat starts moving
    for (unsigned i = 0; rc == 0 && ran_cores && i < 200 && !fw_alive; i++) {  // 1 s
        usleep(5 * 1000);
        if (!scal_init_read_dccm(fd, core, 0, regs, sizeof(regs), &err)) {
            printf("[FWC FAIL] dccm read: %s\n", err.c_str());
            rc = 1;
            break;
        }
        log_state("post-init", (i + 1) * 5000);
        if (regs[ENGINE_ARC_REG_HEARTBEAT / 4] != 0) {
            fw_alive = true;
        } else if (regs[ENGINE_ARC_REG_ASSERT / 4] != 0 || regs[ENGINE_ARC_REG_EXCEPTION / 4] != 0) {
            printf("[FWC FAIL] engine ARC raised assert/exception during post-init\n");
            rc = 1;
            break;
        }
    }
    if (rc == 0 && !ran_cores) {
        printf("[FWC INFO] core not run (partial stage): no FW probe\n");
    } else if (rc == 0 && !fw_alive) {
        printf("[FWC FAIL] engine ARC heartbeat still 0 (fw not running)\n");
        rc = 1;
    } else if (rc == 0) {
        printf("[FWC PASS] engine ARC is executing firmware (heartbeat moving)\n");
    }

    scal_init_release_hbm(fd, pool);
    hlthunk_close(fd);
    return rc;
}

// ---- H4 M4: the SM environment + the combined FW bring-up ------------------

// the counter buffer a rung has active (mapped-CB host view + device VA);
// the SM helpers read counters through it
struct cq_counters {
    uint64_t handle = 0;
    void *   host   = nullptr;
    uint64_t device = 0;
    size_t   size   = 0;
    bool     mapped = false;
};

static cq_counters * g_active_counters = nullptr;

void cq_counters_active(cq_counters * c) {
    g_active_counters = c;
}

cq_counters & cq_counters_for_tag() {
    return *g_active_counters;
}

bool cq_counters_init(int fd, cq_counters & c) {
    c.size = 4 * sm_glbl::CQS_PER_SM * 8;  // every dcore's full CQ set
    if (hlthunk_request_mapped_command_buffer(fd, (uint32_t) c.size, &c.handle) != 0) {
        return false;
    }
    if (gaudi_hlthunk_is_stub()) {
        c.host = (void *) (uintptr_t) c.handle;
    } else {
        void * p = mmap(nullptr, c.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) c.handle);
        if (p == MAP_FAILED) {
            return false;
        }
        c.host   = p;
        c.mapped = true;
    }
    memset(c.host, 0, c.size);
    return hlthunk_get_mapped_cb_device_va_by_handle(fd, c.handle, &c.device) == 0;
}

uint64_t cq_counter_value(const cq_counters & c, uint32_t dcore, uint32_t cq) {
    const uint64_t off = smsync::cq_counter_addr(0, dcore, cq);
    return *(volatile uint64_t *) ((uint8_t *) c.host + off);
}

// stub FW stepper: on the CI stub the ARC models run only when stepped, on a
// card the real FW runs on its own
using fw_step_fn = uint32_t (*)(int);
fw_step_fn stub_fw_step() {
    static fw_step_fn fn = []() -> fw_step_fn {
        if (!on_stub()) {
            return nullptr;
        }
        void * h = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
        return h != nullptr ? (fw_step_fn) dlsym(h, "ggml_gaudi_stub_fw_step") : nullptr;
    }();
    return fn;
}

// poll for ~ms milliseconds calling `sample` every tick, stepping the stub FW;
// returns true as soon as sample() does
template <typename F>
bool fw_poll(unsigned ms, F sample) {
    fw_step_fn step = stub_fw_step();
    for (unsigned i = 0; i < ms / 5; i++) {
        if (step != nullptr) {
            step(-1);
        }
        if (sample()) {
            return true;
        }
        usleep(5 * 1000);
    }
    return false;
}

uint32_t env_u32(const char * name, uint32_t dflt) {
    const char * v = getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return dflt;
    }
    return (uint32_t) strtoul(v, nullptr, 0);
}

bool env_flag(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
}

// default-on knob: unset means enabled, only an explicit 0 disables
bool env_flag_default_on(const char * name) {
    const char * v = getenv(name);
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

// submit a built program; `cpdma` wraps it the way scal does (a 16-byte
// CpDma packet + the program at cb+128)
bool submit_program(hlthunk_session & s, const bringup_program & prog, uint32_t qid, const char * tag,
                    bool cpdma) {
    if (prog.size == 0) {
        printf("[%s FAIL] empty program\n", tag);
        return false;
    }
    hlthunk_session::cb_buffer cb;
    if (!s.alloc_cb(cb, 128 + prog.size)) {
        printf("[%s FAIL] cb alloc\n", tag);
        return false;
    }
    memset(cb.host, 0, 128 + prog.size);
    uint32_t submit_bytes = prog.size;
    // the stub journals CpDma but does not execute the fetched payload (no
    // QMAN model), so the CI path submits the program inline; the card always
    // uses scal's CpDma form
    if (cpdma && on_stub()) {
        cpdma = false;
    }
    if (cpdma) {
        cb::builder w;
        w.cp_dma(cb.device_va + 128, prog.size, cb::barrier::none);
        memcpy(cb.host, w.bytes().data(), w.bytes().size());
        memcpy((uint8_t *) cb.host + 128, prog.bytes, prog.size);
        submit_bytes = (uint32_t) w.bytes().size();
    } else {
        memcpy(cb.host, prog.bytes, prog.size);
    }
    const uint64_t seq    = s.submit(cb, submit_bytes, qid);
    uint32_t       status = 0xFFFF;
    const bool     ok     = seq != 0 && s.wait(seq, g_timeout_us, &status);
    s.free_cb(cb);
    printf("[%s %s] program %u B on qid %u %s (status %u)\n", tag, ok ? "INFO" : "FAIL", prog.size,
           qid, ok ? "completed" : "did NOT complete", status);
    return ok;
}

// submit a raw MsgLong stream (the replay tables are too big for
// bringup_program); same CpDma-on-card / inline-on-stub rule
bool submit_replay_program(hlthunk_session & s, const std::vector<uint8_t> & bytes, uint32_t qid,
                           const char * tag) {
    if (bytes.empty()) {
        return false;
    }
    hlthunk_session::cb_buffer cb;
    if (!s.alloc_cb(cb, 128 + bytes.size())) {
        printf("[%s FAIL] cb alloc (replay)\n", tag);
        return false;
    }
    memset(cb.host, 0, 128 + bytes.size());
    uint32_t submit_bytes = (uint32_t) bytes.size();
    if (!on_stub()) {
        cb::builder w;
        w.cp_dma(cb.device_va + 128, (uint32_t) bytes.size(), cb::barrier::none);
        memcpy(cb.host, w.bytes().data(), w.bytes().size());
        memcpy((uint8_t *) cb.host + 128, bytes.data(), bytes.size());
        submit_bytes = (uint32_t) w.bytes().size();
    } else {
        memcpy(cb.host, bytes.data(), bytes.size());
    }
    const uint64_t seq    = s.submit(cb, submit_bytes, qid);
    uint32_t       status = 0xFFFF;
    const bool     ok     = seq != 0 && s.wait(seq, g_timeout_us, &status);
    s.free_cb(cb);
    printf("[%s %s] monitor replay %zu B on qid %u %s (status %u)\n", tag, ok ? "INFO" : "FAIL",
           bytes.size(), qid, ok ? "completed" : "did NOT complete", status);
    return ok;
}

// copy a cb::builder output into a bringup_program (loud on overflow)
bool wrap_program(const cb::builder & b, bringup_program & out, const char * tag) {
    const std::vector<uint8_t> & bytes = b.bytes();
    if (bytes.size() > sizeof(out.bytes)) {
        printf("[%s FAIL] program overflow (%zu B)\n", tag, bytes.size());
        return false;
    }
    memset(&out, 0, sizeof(out));
    memcpy(out.bytes, bytes.data(), bytes.size());
    out.size = (uint32_t) bytes.size();
    return true;
}

// FW images for a rung: the real /opt/habanalabs/engines_fw file on a card;
// on the CI stub, where no image is installed, a parsable synthesized one
// (the stub models the ARC, not the bytes)
bool load_fw_or_synth(const std::string & path, bool scheduler, fw_image & img, std::string * err) {
    if (scal_init_load_fw_image(path, img, err)) {
        return true;
    }
    if (!on_stub()) {
        return false;
    }
    printf("[FWB INFO] %s missing; synthesizing a stub image (no real FW bytes on CI)\n", path.c_str());
    img = fw_image{};
    img.meta.specs_version       = ARC_FW_INIT_CONFIG_VER;
    img.meta.dccm_section_size   = scheduler ? SCHED_IMAGE_DCCM_BYTES : ENGINE_IMAGE_DCCM_BYTES;
    img.meta.hbm_section_size    = HBM_SLOT_BYTES;
    img.meta.hbm_section_offset  = sizeof(arc_fw_metadata);
    img.meta.dccm_section_offset = sizeof(arc_fw_metadata) + HBM_SLOT_BYTES;
    for (int i = 0; i < 4; i++) {
        img.meta.uuid[i] = scheduler ? SCHED_FW_UUID[i] : ENG_FW_UUID[i];
    }
    img.dccm.assign(img.meta.dccm_section_size, 0);
    img.hbm.assign(img.meta.hbm_section_size, 0);
    img.scheduler   = scheduler;
    img.engine      = !scheduler;
    img.dccm_chunks = scheduler ? 2 : 1;
    return true;
}

// read one word out of a user-mappable HW block (DCCM/OBJS/GLBL): the hw
// block ioctl returns a handle for the whole block, so the offset is applied
// after mapping (identity pointer on the stub, mmap on the card)
bool read_block_word(int fd, uint64_t block_base, uint32_t offset, uint32_t * value) {
    uint32_t size   = 0;
    uint64_t handle = 0;
    if (hlthunk_get_hw_block(fd, block_base, &size, &handle) != 0 || handle == 0 ||
        offset + sizeof(uint32_t) > size) {
        return false;
    }
    if (gaudi_hlthunk_is_stub()) {
        *value = *(const uint32_t *) (uintptr_t) (handle + offset);
        return true;
    }
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
    if (p == MAP_FAILED) {
        return false;
    }
    *value = *(const uint32_t *) ((const uint8_t *) p + offset);
    munmap(p, size);
    return true;
}

// Dump the armed monitors of one SM right after RUN: the FW arms its own
// monitors in pre-init, and an armed monitor whose payload is 0 writes to
// VA 0 (the card's SM AXI error). One mmap, then a full array scan.
void sm_snapshot(int fd, uint32_t dcore, const char * tag) {
    uint32_t       size   = 0;
    uint64_t       handle = 0;
    const uint64_t base   = sm_glbl::objs_base(dcore);
    if (hlthunk_get_hw_block(fd, base, &size, &handle) != 0 || handle == 0 ||
        size < sm_objs::MON_ARM_0 + 4 * 2048) {
        printf("[%s WARN] OBJS snapshot unavailable (dcore %u)\n", tag, dcore);
        return;
    }
    uint8_t * blk    = nullptr;
    bool      mapped = false;
    if (gaudi_hlthunk_is_stub()) {
        blk = (uint8_t *) (uintptr_t) handle;
    } else {
        void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
        if (p == MAP_FAILED) {
            return;
        }
        blk    = (uint8_t *) p;
        mapped = true;
    }
    uint32_t armed = 0, dangling = 0;
    for (uint32_t m = 0; m < 2048; m++) {
        const uint32_t cfg = *(const uint32_t *) (blk + sm_objs::MON_CONFIG_0 + 4 * m);
        const uint32_t arm = *(const uint32_t *) (blk + sm_objs::MON_ARM_0 + 4 * m);
        const uint32_t adl = *(const uint32_t *) (blk + sm_objs::MON_PAY_ADDRL_0 + 4 * m);
        const uint32_t adh = *(const uint32_t *) (blk + sm_objs::MON_PAY_ADDRH_0 + 4 * m);
        if (arm == 0) {
            continue;
        }
        armed++;
        if (adh == 0 && adl == 0) {
            dangling++;
            if (dangling <= 4) {
                printf("[%s DIAG] dcore %u mon %u armed=0x%08x config=0x%x payload=0 "
                       "(dangling: a fire writes VA 0)\n",
                       tag, dcore, m, arm, cfg);
            }
        }
    }
    printf("[%s INFO] dcore %u snapshot: %u armed monitors, %u with payload 0\n", tag, dcore, armed,
           dangling);
    if (mapped) {
        munmap(blk, size);
    }
}

// Full-block dump of the SM GLBL + OBJS blocks (the state diff at RUN,
// oracle-notes §18.2/§18.3): the oracle dumps the same blocks around scal's
// scheduler RUN, tools/hl_sm_diff.py pairs the files. Called just BEFORE our
// RUN — the FW faults within microseconds of it, so a post-RUN snapshot
// cannot exist. dcore0 is not probed: its SM blocks are dark on this part
// (§17.2) and even a get_hw_block on them faults the device (card-observed
// 2026-10-26 — the oracle's dcore0 probe poisoned a whole scal capture).
void sm_dump_one(int fd, const char * dir, const char * tag, uint32_t d, int b) {
    static const uint64_t bases[2] = { sm_glbl::OBJS_DCORE0_BASE, sm_glbl::GLBL_DCORE0_BASE };
    static const char *  names[2]  = { "objs", "glbl" };
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);  // containers start w/o the dir
    const uint64_t base = bases[b] + (uint64_t) d * sm_glbl::DCORE_STRIDE;
    uint32_t       size   = 0;
    uint64_t       handle = 0;
    if (hlthunk_get_hw_block(fd, base, &size, &handle) != 0 || handle == 0 || size == 0) {
        printf("[SM-DUMP INFO] dcore %u %s unavailable\n", d, names[b]);
        return;
    }
    uint8_t * blk    = nullptr;
    bool      mapped = false;
    if (gaudi_hlthunk_is_stub()) {
        blk = (uint8_t *) (uintptr_t) handle;
    } else {
        void * p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, (off_t) handle);
        if (p == MAP_FAILED) {
            printf("[SM-DUMP WARN] dcore %u %s map failed\n", d, names[b]);
            return;
        }
        blk    = (uint8_t *) p;
        mapped = true;
    }
    char path[512];
    snprintf(path, sizeof(path), "%s/sm_%s_%s_d%u.bin", dir, tag, names[b], d);
    FILE * f = fopen(path, "wb");
    if (f) {
        fwrite(blk, 1, size, f);
        fclose(f);
    }
    printf("[SM-DUMP INFO] dcore %u %s size %u -> %s\n", d, names[b], size, f ? path : "(write failed)");
    if (mapped) {
        munmap(blk, size);
    }
}

void sm_dump_blocks(int fd, const char * dir, const char * tag) {
    // the three OBJS blocks, host-proven on the card: dcore0 is dark (§17.2),
    // and each map costs one slot of a small per-fd budget (the oracle's scal
    // captures died on extra maps). dcore3 first: it is the SM the engine
    // configs name, and it survives if an async monitor fault kills the rest.
    sm_dump_one(fd, dir, tag, 3, 0);  // dcore3 objs
    sm_dump_one(fd, dir, tag, 1, 0);  // dcore1 objs
    sm_dump_one(fd, dir, tag, 2, 0);  // dcore2 objs
}


// configure CQs on one dcore + an armed completion-group set with our own ids,
// then prove the environment actively: an SOB increment from a QMAN of that
// dcore moves the CQ counter (plan Step 1). QMAN must already be reset.
// what a probe configured, so it can be quiesced before the process exits
struct sm_env_info {
    uint32_t            dcore    = 0;
    uint32_t            qid      = 0;
    uint32_t            cq_count = 0;
    smsync::sm_id_range ids{};
};

// Leave the SM quiescent: monitors disabled, SOBs cleared, CQs stopped. A
// configured CQ whose counter memory is unmapped when the process exits makes
// the SM write into a dead MMU context — the driver then sees a PMMU fault
// and hard-resets the device (card-observed after the first probe runs).
// disarm only the monitors (keep the CQ state): the FW's own pre-init must
// not collide with a monitor this process armed earlier
void sm_env_disarm(hlthunk_session & s, const sm_env_info & i, const char * tag) {
    if (i.cq_count == 0) {
        return;
    }
    cb::builder b;
    const uint32_t mon_base = i.ids.mon & ~3u;
    for (uint32_t m = 0; m < 4; m++) {
        b.msg_long(smsync::mon_addr(i.dcore, mon_base + m, smsync::mon_reg::config), 0,
                   cb::barrier::none);
    }
    b.msg_long(smsync::sob_addr(i.dcore, i.ids.sob), 0, cb::barrier::none);
    b.msg_long(smsync::sob_addr(i.dcore, i.ids.sob + 1), 0, cb::barrier::none);
    bringup_program prog;
    if (wrap_program(b, prog, tag)) {
        submit_program(s, prog, i.qid, tag, /*cpdma*/ false);
    }
}

void sm_env_quiesce(hlthunk_session & s, const sm_env_info & i, const char * tag) {
    if (i.cq_count == 0) {
        return;
    }
    cb::builder b;
    const uint32_t mon_base = i.ids.mon & ~3u;
    for (uint32_t m = 0; m < 4; m++) {
        b.msg_long(smsync::mon_addr(i.dcore, mon_base + m, smsync::mon_reg::config), 0,
                   cb::barrier::none);
    }
    for (uint32_t cq = 0; cq < i.cq_count; cq++) {
        b.msg_long(sm_glbl::glbl_base(i.dcore) + sm_glbl::CQ_INC_MODE + 4 * cq, 0, cb::barrier::none);
        b.msg_long(sm_glbl::glbl_base(i.dcore) + sm_glbl::CQ_SIZE_LOG2 + 4 * cq, 0, cb::barrier::none);
    }
    b.msg_long(smsync::sob_addr(i.dcore, i.ids.sob), 0, cb::barrier::none);
    b.msg_long(smsync::sob_addr(i.dcore, i.ids.sob + 1), 0, cb::barrier::none);
    bringup_program prog;
    if (wrap_program(b, prog, tag)) {
        submit_program(s, prog, i.qid, tag, /*cpdma*/ false);
    }
}

// Quiet the whole monitor bank + CQ set of one dcore: the replay arms scal's
// 175 monitors, and any that survives our exit fires into an unmapped counter
// buffer (device reset). Run this last, before unmapping.
void sm_quiesce_banks(hlthunk_session & s, uint32_t dcore, uint32_t sm_qid, const char * tag) {
    cb::builder b;
    for (uint32_t m = 0; m < 2048; m++) {
        b.msg_long(smsync::mon_addr(dcore, m, smsync::mon_reg::config), 0, cb::barrier::none);
    }
    for (uint32_t cq = 0; cq < sm_glbl::CQS_PER_SM; cq++) {
        b.msg_long(sm_glbl::glbl_base(dcore) + sm_glbl::CQ_INC_MODE + 4 * cq, 0, cb::barrier::none);
        b.msg_long(sm_glbl::glbl_base(dcore) + sm_glbl::CQ_SIZE_LOG2 + 4 * cq, 0, cb::barrier::none);
    }
    const std::vector<uint8_t> & bytes = b.bytes();
    submit_replay_program(s, bytes, sm_qid, tag);
}


int sm_env_check(hlthunk_session & s, const hlthunk_hw_ip_info & hw_ip, uint32_t dcore, uint32_t sm_qid,
                 uint32_t cq_count, cq_counters & counters, const char * tag,
                 sm_env_info * out = nullptr, bool scal_cq = false) {
    if (!smsync::sm_ids::instance().ensure(s.fd(), dcore, &hw_ip)) {
        printf("[%s FAIL] sm id pools (dcore %u)\n", tag, dcore);
        return 1;
    }
    const smsync::sm_id_range ids = smsync::sm_ids::instance().acquire(dcore);

    // scal_cq: reproduce scal's captured CQ shape exactly (§20) — the CQs its
    // completion groups name, with its ISR ids, and nothing else touched.
    // Our own probe monitors are skipped too: scal's monitor replay programs
    // the banks, and the diff showed the probe's two monitors were the only
    // difference from scal's state.
    if (scal_cq) {
        uint32_t       n = 0;
        const smsync::cq_slot * slots = smsync::scal_cq_shape(dcore, &n);
        if (out != nullptr) {
            *out = sm_env_info{ dcore, sm_qid, n, ids };
        }
        const bringup_program cq_prog = smsync::build_cq_program_scal(dcore, counters.device);
        if (cq_prog.size == 0 || !submit_program(s, cq_prog, sm_qid, tag, true)) {
            return 1;
        }
        (void) slots;
        printf("[%s INFO] dcore %u: scal CQ shape, %u CQs (qid %u)\n", tag, dcore, n, sm_qid);
        return 0;
    }

    if (out != nullptr) {
        *out = sm_env_info{ dcore, sm_qid, cq_count, ids };
    }

    // Program the LBW doorbell too: an *armed* monitor with lbw_en set writes
    // its interrupt id to that address, and a CQ left with lbw_addr = 0 makes
    // that write land on VA 0 (card-observed SM AXI error / PMMU fault when
    // the FW armed its own monitors against our CQs)
    const bringup_program cq_prog =
        smsync::build_cq_program(dcore, 0, cq_count, counters.device, /*with_msix*/ true, ids.intid);
    if (!submit_program(s, cq_prog, sm_qid, tag, true)) {
        return 1;
    }
    printf("[%s INFO] dcore %u: %u CQs -> counters 0x%llx.. (ids sob %u mon %u cq %u, qid %u)\n", tag,
           dcore, cq_count, (unsigned long long) counters.device, ids.sob, ids.mon, ids.cq, sm_qid);

    // a completion-group set with our ids: long-SO reset, force-order SOB,
    // master (long-SO inc), CQ monitor (counter++), then the arm
    cb::builder b;
    const uint32_t mon_base = ids.mon & ~3u;  // a 4-monitor set is aligned
    b.msg_long(smsync::sob_addr(dcore, ids.sob), sm_objs::SOB_LONG_RESET, cb::barrier::none);
    b.msg_long(smsync::sob_addr(dcore, ids.sob), sm_objs::sob_obj_word(0, false, false),
               cb::barrier::none);  // probe: start from 0 so the arm's ==1 fires
    smsync::monitor_desc probe_master{};
    probe_master.dcore        = dcore;
    probe_master.mon_id       = mon_base;
    probe_master.config       = sm_objs::mon_config_word(false, false, 3, false);
    probe_master.payload_addr = smsync::sob_addr(dcore, ids.sob + 1);
    probe_master.payload_data = sm_objs::SOB_LONG_INC;
    smsync::emit_monitor(b, probe_master);
    smsync::monitor_desc cq_mon{};
    cq_mon.dcore        = dcore;
    cq_mon.mon_id       = mon_base + 1;
    cq_mon.config       = sm_objs::mon_config_word(false, true, 0, false);
    cq_mon.payload_addr = ids.cq;
    cq_mon.payload_data = 1;
    smsync::emit_monitor(b, cq_mon);
    // arm the CQ monitor too: the long-form set is scal's shape, but the
    // active probe needs the monitor that owns the counter (scal arms only
    // the master because its CQ monitor is reached through the group cascade)
    b.msg_long(smsync::mon_addr(dcore, mon_base, smsync::mon_reg::arm),
               sm_objs::mon_arm_for_sob(ids.sob, 1, true), cb::barrier::none);
    b.msg_long(smsync::mon_addr(dcore, mon_base + 1, smsync::mon_reg::arm),
               sm_objs::mon_arm_for_sob(ids.sob, 1, true), cb::barrier::none);
    bringup_program mon_prog;
    if (!wrap_program(b, mon_prog, tag) || !submit_program(s, mon_prog, sm_qid, tag, true)) {
        return 1;
    }

    // When a state dump is requested the active check is skipped: it costs a
    // block map per dcore (the per-fd budget is small — the FW bring-up's own
    // maps have to fit) and the dump itself shows the programmed state.
    {
        const char * d = getenv("GAUDI_FW_SM_DUMP");
        if (d && *d) {
            return 0;
        }
    }

    // active check: bump the armed SOB from the same dcore's QMAN
    const uint64_t before = cq_counter_value(counters, dcore, ids.cq);
    cb::builder    ib;
    ib.msg_long(smsync::sob_addr(dcore, ids.sob), sm_objs::sob_obj_word(1, false, true),
                cb::barrier::none);
    bringup_program inc_prog;
    if (!wrap_program(ib, inc_prog, tag) || !submit_program(s, inc_prog, sm_qid, tag, true)) {
        return 1;
    }
    const bool moved = fw_poll(1000, [&]() { return cq_counter_value(counters, dcore, ids.cq) > before; });
    const uint64_t after = cq_counter_value(counters, dcore, ids.cq);
    printf("[%s %s] active SM check: sob %u inc -> cq %u counter %llu -> %llu\n", tag,
           moved ? "PASS" : "FAIL", ids.sob, ids.cq, (unsigned long long) before,
           (unsigned long long) after);

    // passive confirmation: the monitor arm as the SM block now holds it (the
    // card maps dcore1-3's OBJS; the stub keeps the same shadow)
    uint32_t arm = 0;
    if (read_block_word(s.fd(), sm_glbl::objs_base(dcore), sm_objs::MON_ARM_0 + 4 * mon_base, &arm)) {
        const uint32_t exp = sm_objs::mon_arm_for_sob(ids.sob, 1, true);
        printf("[%s %s] OBJS readback arm[%u] = 0x%08x (expected 0x%08x)\n", tag,
               arm == exp ? "INFO" : "WARN", mon_base, arm, exp);
        if (arm != exp) {
            return 1;  // passive double-check of the same programming
        }
    }
    return moved ? 0 : 1;
}

// fw_sm_config — H4 M4/Step 1: the sync-manager environment on the dcore the
// engine configs name (3), verified actively. No FW needed.
int rung_fw_sm_config() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[SMC FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[SMC FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // no FW on a fresh load
    // the hw-block ioctl (every DCCM/SM map below) is debug-mode gated on the
    // real driver; the stub mirrors the gate
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[SMC FAIL] debug mode\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint32_t dcore = env_u32("GAUDI_SM_DCORE", 3);
    const uint32_t qid   = env_u32("GAUDI_SM_QID", gaudi2_tpc_qid(dcore * GAUDI2_TPC_PER_DCORE));
    if (dcore > 3) {
        printf("[SMC FAIL] GAUDI_SM_DCORE must be 0-3\n");
        hlthunk_close(fd);
        return 1;
    }
    if (gaudi2_qid_dcore(qid) != dcore) {
        printf("[SMC FAIL] qid %u is not a dcore %u queue (SM writes only reach a QMAN's own dcore)\n", qid,
               dcore);
        hlthunk_close(fd);
        return 1;
    }

    cq_counters counters;
    if (!cq_counters_init(fd, counters)) {
        printf("[SMC FAIL] counter buffer\n");
        hlthunk_close(fd);
        return 1;
    }
    cq_counters_active(&counters);

    int         rc = 0;
    sm_env_info info;
    if (!bringup_reset_qman(s, qid, "SMC")) {
        rc = 1;
    } else {
        // 32 CQs cover the completion groups the capture programs per dcore
        rc = sm_env_check(s, s.hw_ip(), dcore, qid, 32, counters, "SMC", &info);
    }
    sm_env_quiesce(s, info, "SMC");  // no live CQ may outlive the counter buffer

    cq_counters_active(nullptr);
    hlthunk_memory_unmap(fd, counters.device);
    hlthunk_destroy_command_buffer(fd, counters.handle);
    gaudi_sched_arc_debug_mode_release(fd);
    hlthunk_close(fd);
    printf("[SMC %s] SM environment on dcore %u %s\n", rc == 0 ? "PASS" : "FAIL", dcore,
           rc == 0 ? "verified" : "NOT verified");
    return rc;
}

// fw_bringup — H4 M4/Step 2 internals, split (h60 item 1) so the init can run
// on a caller-owned fd: fw_bringup_init() runs the sequence through the
// RUN+canary/engine steps, fw_bringup_teardown() does the quiesce/unmap/release
// the rung used to do at its end. The split is a pure move: rung_fw_bringup()
// = open -> init -> teardown -> close, with the same prints and exit codes.
struct fw_bringup_state {
    hlthunk_session s;
    hbm_pool        pool;
    cq_counters     counters;
    sm_env_info     sched_sm;
    sm_env_info     eng_sm;
};

struct fw_bringup_init_result {
    uint32_t steps = 0x7f;
    int      rc    = 1;
    bool     fatal = false;  // the old early return: caller closes fd, no summary
};

// Init on an already-open fd. Leaves fd open; on !fatal the caller owns every
// resource in `st` and must call fw_bringup_teardown().
fw_bringup_init_result fw_bringup_init(int fd, fw_bringup_state & st) {
    constexpr uint32_t STEP_HALT     = 0x01;
    constexpr uint32_t STEP_SM       = 0x02;
    constexpr uint32_t STEP_SCHED    = 0x04;
    constexpr uint32_t STEP_SCHED_HB = 0x08;
    constexpr uint32_t STEP_NOP      = 0x10;
    constexpr uint32_t STEP_ENGINE   = 0x20;
    constexpr uint32_t STEP_ACTIVATE = 0x40;
    constexpr uint32_t STEP_ALL      = 0x7F;

    const uint32_t steps     = env_u32("GAUDI_FW_STEPS", STEP_ALL) & STEP_ALL;
    const uint32_t sched_arc = env_u32("GAUDI_FW_SCHED_ARC", 1);
    // scheduler qmans: ARC0-3 = dcore1 TPC0-3 (60/64/68/72), ARC4/5 the MME
    // slaves of dcore1/dcore3 (56/128) — scal's default.json
    const uint32_t sched_qid =
        sched_arc <= 3 ? GAUDI2_QID_SCHED_ARCFARM_0 + 4 * sched_arc
                       : (sched_arc == 4 ? GAUDI2_QID_SCHED_DCORE1_MME : GAUDI2_QID_SCHED_DCORE3_MME);
    const uint32_t eng_core = env_u32("GAUDI_M3B_CORE", CPU_ID_TPC_QMAN_ARC0);

    struct eng_target {
        uint32_t     core;
        uint32_t     qid;
        const char * image;
        bool         compute;
    };
    static const eng_target k_engines[] = {
        { CPU_ID_TPC_QMAN_ARC0, 20, "eng_tpc_cmpt.bin", true },
        { 41,                   0,  "eng_pdma_rx.bin",  false },
        // Same dcore0-vs-rest pair as the M3b table: a plain dcore1 TPC and
        // the dcore2 MME. NOTE (§11.26): bfe_mme_mask=0x3 stubs dcore2/3 MME
        // on this part, so ARC1/qid 92 is a stub block - core 31/qid 16 is
        // the card's only real MME and is kept reachable here for A/B.
        { 12,                   60, "eng_tpc_cmpt.bin", true },
        { CPU_ID_MME_QMAN_ARC0, 16, "eng_mme_cmpt.bin", true },
        { CPU_ID_MME_QMAN_ARC1, 92, "eng_mme_cmpt.bin", true },
    };
    const eng_target * eng = nullptr;
    for (const auto & t : k_engines) {
        if (t.core == eng_core) {
            eng = &t;
        }
    }
    if (eng == nullptr) {
        printf("[FWB FAIL] unsupported engine core %u (6, 41, 12, 31, 32)\n", eng_core);
        return { steps, 1, true };
    }
    // The engine-side SM environment goes on the SM the engine configs *name*
    // (dcore3: cmpt_csg_sob_id_base 0x6400), which is also the only dcore whose
    // SM a same-dcore QMAN can reach from the compute queues. dcore0's SM is
    // dark on this part (§17.2), so it is never programmed.
    const uint32_t eng_sm_dcore = env_u32("GAUDI_FW_ENG_SM_DCORE", 3);
    const uint32_t eng_sm_qid   = env_u32("GAUDI_FW_ENG_SM_QID",
                                          gaudi2_tpc_qid(eng_sm_dcore * GAUDI2_TPC_PER_DCORE));
    // The six schedulers scal brings up together (`ENGINES cmd=RUN n=6
    // ids=0..5`, §17): ARC farm 0-3 are driven by dcore1 TPC QMANs
    // (60/64/68/72); ARC 4/5 are the MME slaves, submitting through their own
    // QMAN in the local aperture. GAUDI_FW_SCHED_ALL=0 restricts the run to
    // GAUDI_FW_SCHED_ARC.
    struct sched_target {
        uint32_t     arc;
        uint32_t     qid;
        uint32_t     core;
        bool         local;
        const char * name;
    };
    static const sched_target k_all_scheds[6] = {
        { 0, GAUDI2_QID_SCHED_ARCFARM_0, 0, false, "compute_media" },
        { 1, GAUDI2_QID_SCHED_ARCFARM_1, 1, false, "scaleout_recv" },
        { 2, GAUDI2_QID_SCHED_ARCFARM_2, 2, false, "scaleout_send" },
        { 3, GAUDI2_QID_SCHED_ARCFARM_3, 3, false, "gc_reduction" },
        { 4, GAUDI2_QID_SCHED_DCORE1_MME, 4, true, "scaleup_recv" },
        { 5, GAUDI2_QID_SCHED_DCORE3_MME, 5, true, "scaleup_send" },
    };
    sched_target targets[6] = {};
    uint32_t     n_targets  = 0;
    if (env_flag_default_on("GAUDI_FW_SCHED_ALL")) {
        for (uint32_t i = 0; i < 6; i++) {
            targets[n_targets++] = k_all_scheds[i];
        }
    } else {
        targets[0] = { sched_arc, sched_qid, sched_arc, sched_arc >= 4, "selected" };
        n_targets  = 1;
    }
    // GAUDI_FW_NOLOCAL=1 forces local=false everywhere. `local` is the one flag
    // that selects QMAN_LOCAL_ADDRESS (gaudi-scal-init.cpp:1012) as the config
    // program's c_local_address, and the card splits exactly along it: arcs 0-3
    // (local=false) pass, arcs 4/5 and every engine core (local=true) die
    // post-RUN with a PMMU write fault on 0xfca00000. If the local form is the
    // fault, physical addressing makes them behave like the arcs that work.
    if (env_flag("GAUDI_FW_NOLOCAL")) {
        for (uint32_t i = 0; i < n_targets; i++) {
            targets[i].local = false;
        }
    }
    const uint32_t sched_dcore = gaudi2_qid_dcore(targets[0].qid);
    const uint32_t eng_dcore   = eng_sm_dcore;
    printf("[FWB INFO] steps 0x%x: %u scheduler(s) (%s), engine core %u (qid %u, dcore %u)\n", steps,
           n_targets, n_targets > 1 ? "all six, scal's order" : "selected", eng->core, eng->qid,
           eng_dcore);

    hlthunk_session & s        = st.s;
    hbm_pool &        pool     = st.pool;
    cq_counters &     counters = st.counters;
    sm_env_info &     sched_sm = st.sched_sm;
    sm_env_info &     eng_sm   = st.eng_sm;
    if (!s.attach(fd)) {
        printf("[FWB FAIL] session attach\n");
        return { steps, 1, true };
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);  // nothing is running yet
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[FWB FAIL] debug mode\n");
        return { steps, 1, true };
    }

    const std::string dir = g_fw_dir.empty() ? "/opt/habanalabs/engines_fw" : g_fw_dir;
    std::string       err;

    // 0. context blocks: scal maps the scheduler DCCMs + AUX windows and the
    // three SMs' OBJS/GLBL blocks during its init (API-level oracle trace,
    // notes §22). Device-side accesses by the FW are resolved in this user
    // context, so the set has to match before anything is RUN.
    if (env_flag_default_on("GAUDI_FW_CTX_MAP")) {
        if (!scal_init_map_context(fd, &err)) {
            printf("[FWB-CTX FAIL] %s\n", err.c_str());
            return { steps, 1, true };
        }
        printf("[FWB-CTX PASS] scheduler DCCM+AUX, SM OBJS/GLBL mapped (scal's set)\n");
    }

    // The config programs' PCI region tells the FW where *our* host memory
    // lives. scal's captured constant is its own aperture; using it sends the
    // FW's host accesses to memory this process never mapped (PCIE decode
    // error / PMMU fault on va 0 at pre-init).
    uint64_t host_aperture = 0;
    if (!scal_init_host_aperture_for(fd, &host_aperture, &err)) {
        printf("[FWB-CTX FAIL] %s\n", err.c_str());
        return { steps, 1, true };
    }
    printf("[FWB-CTX INFO] host aperture 0x%llx (config PCI region)\n",
           (unsigned long long) host_aperture);

    // 1. halt every core this invocation touches + reset its QMAN
    if ((steps & STEP_HALT) != 0) {
        bool ok = true;
        for (uint32_t i = 0; i < n_targets; i++) {
            if (gaudi2_queue_to_arc_cpu(targets[i].qid) == GAUDI2_ARC_CPU_INVALID) {
                printf("[FWB-HALT FAIL] scheduler qid %u has no ARC\n", targets[i].qid);
                ok = false;
                continue;
            }
            ok = bringup_reset_qman(s, targets[i].qid, "FWB-HALT") && ok;
        }
        ok = bringup_reset_qman(s, eng->qid, "FWB-HALT") && ok;
        printf("[FWB-HALT %s] %u scheduler QMAN(s) + engine qid %u reset\n", ok ? "PASS" : "FAIL",
               n_targets, eng->qid);
        if (!ok) {
            return { steps, 1, true };
        }
    }

    // the HBM pool is process-owned device state for the whole sequence
    if (!scal_init_alloc_hbm_pool(fd, pool, &err)) {
        printf("[FWB FAIL] hbm pool: %s\n", err.c_str());
        return { steps, 1, true };
    }

    if (!cq_counters_init(fd, counters)) {
        printf("[FWB FAIL] counter buffer\n");
        scal_init_release_hbm(fd, pool);
        return { steps, 1, true };
    }
    cq_counters_active(&counters);

    int         rc = 0;

    // 2. the SM environment on every dcore the FW configs touch. scal
    // configures all 64 CQs of dcore1-3; a CQ a monitor references but that
    // was never configured has base 0 and faults the SM (card-observed:
    // SM1_AXI_ERROR_RESPONSE on an armed monitor write). dcore0's SM is dark
    // and is never programmed (§17.2).
    if (rc == 0 && (steps & STEP_SM) != 0) {
        // when scal's monitor environment is replayed, the CQ banks must take
        // scal's exact shape too (§20): its completion groups name CQs 0-30 per
        // dcore, not all 64
        const bool replay_on = env_flag_default_on("GAUDI_FW_SM_REPLAY");
        if (sched_dcore > 3) {
            printf("[FWB-SM FAIL] scheduler qid %u has no dcore SM\n", sched_qid);
            rc = 1;
        } else if (sm_env_check(s, s.hw_ip(), sched_dcore, sched_qid, sm_glbl::CQS_PER_SM, counters,
                                "FWB-SM", &sched_sm, replay_on) != 0) {
            rc = 1;
        }
        if (rc == 0 && eng_dcore != sched_dcore) {
            if (gaudi2_qid_dcore(eng_sm_qid) != eng_dcore) {
                printf("[FWB-SM FAIL] qid %u cannot reach dcore %u's SM\n", eng_sm_qid, eng_dcore);
                rc = 1;
            } else if (sm_env_check(s, s.hw_ip(), eng_dcore, eng_sm_qid, sm_glbl::CQS_PER_SM, counters,
                                    "FWB-SM", &eng_sm, replay_on) != 0) {
                rc = 1;
            }
        }
        // the remaining engine dcore (2): the captured scheduler program arms
        // monitors on it, so its CQ state has to be valid too
        if (rc == 0) {
            for (uint32_t d = 1; d <= 3; d++) {
                if (d == sched_dcore || d == eng_dcore) {
                    continue;
                }
                sm_env_info other;
                if (sm_env_check(s, s.hw_ip(), d, gaudi2_tpc_qid(d * GAUDI2_TPC_PER_DCORE),
                                 sm_glbl::CQS_PER_SM, counters, "FWB-SM", &other, replay_on) != 0) {
                    rc = 1;
                }
            }
        }
        // replay scal's own configureMonitors environment: 175 armed monitors
        // across dcore1-3 with their payloads pointing at the CQs just
        // configured. The FW's pre-init re-arms monitors, so it needs scal's
        // payloads, not our probe's.
        if (rc == 0 && env_flag_default_on("GAUDI_FW_SM_REPLAY")) {
            uint32_t                          n  = 0;
            const smsync::sm_replay_program * rp = smsync::scal_sm_replay(&n);
            for (uint32_t i = 0; i < n && rc == 0; i++) {
                if (!submit_replay_program(s, smsync::build_sm_replay_program(rp[i]), rp[i].qid,
                                           "FWB-SM")) {
                    rc = 1;
                }
            }
            if (rc == 0) {
                printf("[FWB-SM PASS] scal's monitor environment replayed (%u programs)\n", n);
            }
        } else {
            // without the replay the probe's armed monitors must go
            sm_env_disarm(s, sched_sm, "FWB-SM");
            sm_env_disarm(s, eng_sm, "FWB-SM");
        }
        if (rc == 0) {
            printf("[FWB-SM PASS] SM environments configured (dcores %u, %u)\n", sched_dcore, eng_dcore);
            // the GLBL/CQ-bank state is final here and nothing writes it again
            // before RUN; dump it now because a 4th block map at the pre-RUN
            // point can fault the device (see sm_dump_blocks)
            // the GLBL dump is opt-in: the block maps, but reading it is a
            // privileged access — the driver logs "Error due to un-priv read,
            // addr 0x1000007ffc31e000" and hard-resets the device
            const char * sm_dir = getenv("GAUDI_FW_SM_DUMP");
            if (sm_dir && *sm_dir && env_flag("GAUDI_FW_SM_DUMP_GLBL")) {
                sm_dump_one(fd, sm_dir, "ours", 1, 1);  // dcore1 glbl (FATAL unless intended)
            }
        }
    }

    // 3. the schedulers: DCCM image, HBM slot, config, program - then RUN all
    // of them together, scal's form
    fw_image sched_img;
    bool     sched_ran    = false;
    uint32_t skipped_mask = 0;
    if (rc == 0 && (steps & STEP_SCHED) != 0) {
        if (!load_fw_or_synth(dir + "/sched_cmpt_media.bin", /*scheduler*/ true, sched_img, &err)) {
            printf("[FWB-SCHED FAIL] image: %s\n", err.c_str());
            rc = 1;
        }
        for (uint32_t i = 0; rc == 0 && i < n_targets; i++) {
            const sched_target & t  = targets[i];
            // the MME slaves' two-half DCCM load is not pinned down yet (a
            // wrong copy program wedges the QMAN), so they are opt-in
            if (t.local && !env_flag("GAUDI_FW_SCHED_MME")) {
                printf("[FWB-SCHED SKIP] %s (arc %u): MME slave load disabled (GAUDI_FW_SCHED_MME=1 enables)\n", t.name, t.arc);
                skipped_mask |= 1u << i;
                continue;
            }
            const uint32_t       cs[1] = { t.core };
            // farm ARCs have a contiguous 64 KB host-writable DCCM; the MME
            // slaves have a 32 KB window + a half-select bit (scal's two-half
            // load through the QMAN)
            const bool dccm_ok =
                scal_init_halt_cores(fd, cs, 1, &err) &&
                (t.local ? (gaudi_hlthunk_is_stub() || env_flag("GAUDI_FW_MME_QMAN"))
                               ? scal_init_load_dccm_mme(fd, t.core, t.qid, sched_img, &err)
                               : scal_init_load_dccm_mme_direct(fd, t.core, sched_img, true, &err)
                         : scal_init_load_dccm(fd, t.core, sched_img, true, &err));
            if (!dccm_ok) {
                if (t.local && !env_flag("GAUDI_FW_SCHED_STRICT")) {
                    // the MME-slave two-half DCCM load is still being pinned
                    // down; a core without its full image must not be RUN
                    printf("[FWB-SCHED SKIP] %s (arc %u): dccm: %s\n", t.name, t.arc, err.c_str());
                    skipped_mask |= 1u << i;
                    continue;
                }
                printf("[FWB-SCHED FAIL] %s (arc %u): dccm: %s\n", t.name, t.arc, err.c_str());
                rc = 1;
                break;
            }
            if (!scal_init_write_hbm(fd, pool, t.core, sched_img, &err)) {
                printf("[FWB-SCHED FAIL] %s (arc %u): hbm: %s\n", t.name, t.arc, err.c_str());
                rc = 1;
                break;
            }

            // config: scal's captured blob for this arc (the ported fill on demand)
            std::vector<uint8_t> cfg_blob(smsync::SCHEDULER_CONFIG_BYTES, 0);
            if (env_flag("GAUDI_FW_SCHED_CFG")) {
                fwcfg::scheduler_config      cfg{};
                smsync::scheduler_cfg_params p{};
                p.psoc_arc_intr_addr = (uint32_t) s.hw_ip().engine_core_interrupt_reg_addr;
                smsync::fill_scheduler_config(cfg, p);
                memcpy(cfg_blob.data(), &cfg, sizeof(cfg));
            } else if (!smsync::fill_scheduler_config_ref(cfg_blob.data(), (uint32_t) cfg_blob.size(),
                                                           t.arc)) {
                printf("[FWB-SCHED FAIL] %s: reference config (arc %u)\n", t.name, t.arc);
                rc = 1;
                break;
            }
            // config slots 7.. : one per scheduler, in the image pool region
            const uint32_t cfg_slot = 7 + i;
            const uint32_t cfg_addr = scal_init_slot_core_addr(pool, cfg_slot);
            fw_image       cfg_img;
            cfg_img.hbm = cfg_blob;
            if (!scal_init_write_hbm(fd, pool, cfg_slot, cfg_img, &err)) {
                printf("[FWB-SCHED FAIL] %s: config write: %s\n", t.name, err.c_str());
                rc = 1;
                break;
            }

            core_config cc;
            cc.core_id     = t.core;
            cc.dccm_block  = scal_init_dccm_block(t.core);
            cc.config_addr = cfg_addr;
            cc.config_size = (uint32_t) cfg_blob.size();
            cc.hbm_base_va = pool.device_va;
            cc.hbm_offset  = t.core * HBM_SLOT_BYTES;
            cc.local       = t.local;  // MME slaves program through the local aperture
            cc.qman_dccm   = t.local ? QMAN_LOCAL_ADDRESS
                                     : scal_init_dccm_block(gaudi2_queue_to_arc_cpu(t.qid));
            cc.pci_region_va = host_aperture;  // our host aperture, not scal's
            cc.stages      = CFG_STAGE_ALL;

            // a captured program is replayed verbatim with our pool/SP values;
            // otherwise the synthesized program (arc 1's captured tail only)
            const std::vector<uint8_t> & captured = smsync::scal_scheduler_program(t.arc);
            const bringup_program        prog =
                env_flag("GAUDI_FW_SCHED_RAW") ? scal_init_build_config_program(cc)
                : !captured.empty()
                    ? smsync::build_scheduler_program_replay(captured.data(), (uint32_t) captured.size(), cc)
                    : smsync::build_scheduler_program(cc, t.arc == 1 && !env_flag("GAUDI_FW_SCHED_NO_TAIL"));
            printf("[FWB-SCHED INFO] %-14s arc %u core %u qid %u: %u B (aux 0x%llx, SP0 0x%08x, "
                   "SP1 0x%08x, SP2 0x%08x, %s)\n",
                   t.name, t.arc, t.core, t.qid, prog.size,
                   (unsigned long long) scal_init_aux_addr(cc), scal_init_fence_sp_value(cc), cfg_addr,
                   cc.config_size, captured.empty() ? "synthesized" : "captured");
            if (!submit_program(s, prog, t.qid, "FWB-SCHED", true)) {
                rc = 1;
                break;
            }
        }
        if (rc == 0) {
            uint32_t cores[6] = {};
            uint32_t n_run    = 0;
            for (uint32_t i = 0; i < n_targets; i++) {
                if ((skipped_mask & (1u << i)) == 0) {
                    cores[n_run++] = targets[i].core;
                }
            }
            if (n_run == 0) {
                printf("[FWB-SCHED FAIL] no scheduler could be prepared\n");
                rc = 1;
            } else {
                // state at RUN, before the ioctl: the diff target against the
                // oracle's pre-RUN dumps (GAUDI_FW_SM_DUMP = output dir)
                const char * sm_dir = getenv("GAUDI_FW_SM_DUMP");
                if (sm_dir && *sm_dir) {
                    sm_dump_blocks(fd, sm_dir, "ours");
                }
                if (!scal_init_run_cores(fd, cores, n_run, &err)) {
                    printf("[FWB-SCHED FAIL] RUN: %s\n", err.c_str());
                    rc = 1;
                } else {
                    sched_ran = true;
                    printf("[FWB-SCHED PASS] %u scheduler core(s) out of halt\n", n_run);
                    if (env_flag("GAUDI_FW_SM_SNAP")) {
                        for (uint32_t d = 1; d <= 3; d++) {
                            sm_snapshot(fd, d, "FWB-SNAP");
                        }
                    }
                }
            }
        }
    }

    // 4. scheduler handshake, per core: sched_type (pre-init), then the canary,
    // then the heartbeat - the order the oracle timeline pinned
    if (rc == 0 && sched_ran && (steps & STEP_SCHED_HB) != 0) {
        struct sched_regs {
            uint32_t canary, hb, type, assert_, exc;
        };
        auto read_regs = [&](uint32_t core, sched_regs & r) {
            uint32_t w[6] = {};
            if (!scal_init_read_dccm(fd, core, SCHED_REG_CANARY, w, sizeof(w), &err)) {
                return false;
            }
            r = { w[0], w[1], w[2], w[4], w[5] };  // +0/+4/+8/+16/+20 (assert/exception)
            return true;
        };
        const uint32_t reg_off = SCHED_REG_CANARY;

        // phase 1: pre-init per scheduler
        bool all_pre = true;
        for (uint32_t i = 0; i < n_targets; i++) {
            if ((skipped_mask & (1u << i)) != 0) {
                continue;
            }
            sched_regs r{};
            const bool pre = fw_poll(2000, [&]() {
                if (!read_regs(targets[i].core, r)) {
                    return false;
                }
                return r.type != 0;
            });
            printf("[FWB-SCHED-HB %s] %-14s arc %u pre-init: type %u canary 0x%08x hb %u\n",
                   pre ? "PASS" : "FAIL", targets[i].name, targets[i].arc, r.type, r.canary, r.hb);
            all_pre = all_pre && pre;
        }

        // phase 2: the handshake scal's activateEngines performs
        if (all_pre) {
            for (uint32_t i = 0; i < n_targets; i++) {
                if ((skipped_mask & (1u << i)) != 0) {
                    continue;
                }
                const uint32_t canary = SCAL_INIT_COMPLETED;
                if (!scal_init_write_dccm(fd, targets[i].core, reg_off, &canary, sizeof(canary), &err)) {
                    printf("[FWB-SCHED-HB FAIL] %s: canary write: %s\n", targets[i].name, err.c_str());
                    rc = 1;
                }
            }
        } else {
            rc = 1;
        }

        // phase 3: heartbeat per scheduler
        if (rc == 0) {
            for (uint32_t i = 0; i < n_targets; i++) {
                if ((skipped_mask & (1u << i)) != 0) {
                    continue;
                }
                sched_regs r{};
                const bool alive = fw_poll(2000, [&]() {
                    if (!read_regs(targets[i].core, r)) {
                        return false;
                    }
                    return r.hb != 0;
                });
                printf("[FWB-SCHED-HB %s] %-14s arc %u: type %u hb %u assert 0x%x exc 0x%x\n",
                       alive ? "PASS" : "FAIL", targets[i].name, targets[i].arc, r.type, r.hb, r.assert_,
                       r.exc);
                if (!alive) {
                    rc = 1;
                }
            }
        }
    }

    // 5. the NOP kernel (compute engines only; the consuming field is a probe)
    uint64_t nop_addr = 0;
    if (rc == 0 && eng->compute && (steps & STEP_NOP) != 0 && env_flag("GAUDI_FW_NOP")) {
        uint8_t blob[TPC_NOP_KERNEL_BYTES];
        scal_init_build_nop_kernel(blob);
        const uint32_t slot = 47;  // 256 KB slots are 2 KB aligned
        fw_image       nop_img;
        nop_img.hbm.assign(blob, blob + sizeof(blob));
        if (!scal_init_write_hbm(fd, pool, slot, nop_img, &err)) {
            printf("[FWB-NOP FAIL] write: %s\n", err.c_str());
            rc = 1;
        } else {
            nop_addr = scal_init_slot_core_addr(pool, slot);
            printf("[FWB-NOP PASS] %u B NOP kernel at core 0x%08x\n", TPC_NOP_KERNEL_BYTES,
                   (uint32_t) nop_addr);
        }
    }

    // 6. the engine: DCCM + HBM + config + program + RUN + handshake
    if (rc == 0 && (steps & STEP_ENGINE) != 0) {
        fw_image eng_img;
        if (!load_fw_or_synth(dir + "/" + eng->image, /*scheduler*/ false, eng_img, &err)) {
            printf("[FWB-ENG FAIL] image: %s\n", err.c_str());
            rc = 1;
        }
        const uint32_t cores[1] = { eng->core };
        // h209: the MME QMAN ARC exposes DCCM as two 32 KB halves behind a
        // window select, so the generic loader's readback fails past 8 KB on
        // core 31 (the same gap rung_fw_config_eng closes). Non-MME cores take
        // the identical shipped path; GAUDI_M3B_GENERIC_DCCM forces the old
        // loader as the control arm.
        const bool is_mme_core =
            eng->core == CPU_ID_MME_QMAN_ARC0 || eng->core == CPU_ID_MME_QMAN_ARC1;
        if (rc == 0 && (!scal_init_halt_cores(fd, cores, 1, &err) ||
                        !(env_flag("GAUDI_M3B_SCAL_DCCM")
                              ? scal_init_load_dccm_scal(fd, eng->core, eng->qid, eng_img,
                                                          /*upper_cp=*/true, &err)
                              : (is_mme_core && !env_flag("GAUDI_M3B_GENERIC_DCCM"))
                                    ? scal_init_load_dccm_mme(fd, eng->core, eng->qid, eng_img,
                                                               &err)
                                    : scal_init_load_dccm(fd, eng->core, eng_img, true, &err)) ||
                        !scal_init_write_hbm(fd, pool, eng->core, eng_img, &err))) {
            printf("[FWB-ENG FAIL] image load: %s\n", err.c_str());
            rc = 1;
        }

        // config: scal's captured 252-B blob (the only layout the FW accepted)
        std::vector<uint8_t> cfg_blob(SCAL_ENGINE_CONFIG_BYTES, 0);
        if (rc == 0 && !scal_init_fill_engine_config_ref(cfg_blob.data(), (uint32_t) cfg_blob.size(),
                                                         eng->core)) {
            printf("[FWB-ENG FAIL] reference config\n");
            rc = 1;
        }
        if (rc == 0 && nop_addr != 0) {
            // field-by-field probe: which dword carries the kernel address
            const uint32_t field = env_u32("GAUDI_FW_NOP_FIELD", 0x14);
            if (field + 4 <= cfg_blob.size()) {
                const uint32_t v = (uint32_t) nop_addr;
                memcpy(cfg_blob.data() + field, &v, sizeof(v));
                printf("[FWB-ENG INFO] NOP kernel address 0x%08x patched at cfg+0x%x\n", v, field);
            }
        }
        const uint32_t cfg_addr = scal_init_slot_core_addr(pool, 8);
        if (rc == 0) {
            fw_image cfg_img;
            cfg_img.hbm = cfg_blob;
            if (!scal_init_write_hbm(fd, pool, 8, cfg_img, &err)) {
                printf("[FWB-ENG FAIL] config write: %s\n", err.c_str());
                rc = 1;
            }
        }

        core_config cc;
        cc.core_id     = eng->core;
        cc.dccm_block  = scal_init_dccm_block(eng->core);
        cc.config_addr = cfg_addr;
        cc.config_size = (uint32_t) cfg_blob.size();
        cc.hbm_base_va = pool.device_va;
        cc.hbm_offset  = eng->core * HBM_SLOT_BYTES;
        cc.qman_dccm   = scal_init_dccm_block(gaudi2_queue_to_arc_cpu(eng->qid));
        cc.local       = !env_flag("GAUDI_FW_NOLOCAL");
        cc.pci_region_va = host_aperture;  // our host aperture, not scal's
        cc.stages      = CFG_STAGE_ALL;
        const bringup_program prog = scal_init_build_config_program(cc);
        if (rc == 0 && !submit_program(s, prog, eng->qid, "FWB-ENG", true)) {
            rc = 1;
        }
        if (rc == 0 && !scal_init_run_cores(fd, cores, 1, &err)) {
            printf("[FWB-ENG FAIL] RUN: %s\n", err.c_str());
            rc = 1;
        }

        // the handshake, in the reference order
        uint32_t regs[12] = {};
        if (rc == 0) {
            const bool pre = fw_poll(2000, [&]() {
                if (!scal_init_read_dccm(fd, eng->core, 0, regs, sizeof(regs), &err)) {
                    return false;
                }
                return regs[ENGINE_ARC_REG_ENG_TYPE / 4] != 0;
            });
            if (!pre) {
                printf("[FWB-ENG FAIL] pre-init: eng_type still 0\n");
                rc = 1;
            } else {
                printf("[FWB-ENG INFO] pre-init done (eng_type %u)\n", regs[ENGINE_ARC_REG_ENG_TYPE / 4]);
                const uint32_t canary = SCAL_INIT_COMPLETED;
                if (!scal_init_write_dccm(fd, eng->core, ENGINE_ARC_REG_CANARY, &canary, sizeof(canary),
                                          &err)) {
                    printf("[FWB-ENG FAIL] canary write: %s\n", err.c_str());
                    rc = 1;
                }
            }
        }
        if (rc == 0) {
            const bool alive = fw_poll(2000, [&]() {
                if (!scal_init_read_dccm(fd, eng->core, 0, regs, sizeof(regs), &err)) {
                    return false;
                }
                return regs[ENGINE_ARC_REG_HEARTBEAT / 4] != 0;
            });
            printf("[FWB-ENG %s] heartbeat %u eng_type %u assert 0x%x exc 0x%x\n", alive ? "PASS" : "FAIL",
                   regs[ENGINE_ARC_REG_HEARTBEAT / 4], regs[ENGINE_ARC_REG_ENG_TYPE / 4],
                   regs[ENGINE_ARC_REG_ASSERT / 4], regs[ENGINE_ARC_REG_EXCEPTION / 4]);
            if (!alive) {
                rc = 1;
            }
        }
    }

    // 7. activation: everything brought up in this run holds its canary and
    // ticks (activateEngines writes the canary the steps above already did)
    if (rc == 0 && (steps & STEP_ACTIVATE) != 0) {
        printf("[FWB-ACT PASS] brought-up cores canaried + running (scheduler %u, engine %u)\n",
               n_targets, eng->core);
    }

    // teardown is the caller's step (fw_bringup_teardown): a chained caller
    // submits its work after this point and before the quiesce/unmap/release.
    return { steps, rc, false };
}

// The rung's old teardown, unchanged: leave no live CQ or armed monitor behind
// (the counter buffer is about to be unmapped and a later SM write would fault
// the device into a reset), release the FW HBM pool and the debug-mode
// refcount. The fd stays open — the caller owns it.
void fw_bringup_teardown(int fd, fw_bringup_state & st) {
    sm_env_quiesce(st.s, st.sched_sm, "FWB-SM");
    sm_env_quiesce(st.s, st.eng_sm, "FWB-SM");
    for (uint32_t d = 1; d <= 3; d++) {
        sm_quiesce_banks(st.s, d, gaudi2_tpc_qid(d * GAUDI2_TPC_PER_DCORE), "FWB-SM");
    }
    cq_counters_active(nullptr);
    hlthunk_memory_unmap(fd, st.counters.device);
    hlthunk_destroy_command_buffer(fd, st.counters.handle);
    scal_init_release_hbm(fd, st.pool);
    gaudi_sched_arc_debug_mode_release(fd);
}

// fw_bringup — H4 M4/Step 2: the whole scal init sequence in one process,
// with GAUDI_FW_STEPS (bitmask) selecting how far to go. One diagnostic
// state per invocation.
int rung_fw_bringup() {
    const int fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    if (fd < 0) {
        printf("[FWB FAIL] open\n");
        return 1;
    }
    fw_bringup_state st;
    const fw_bringup_init_result r = fw_bringup_init(fd, st);
    if (r.fatal) {
        hlthunk_close(fd);
        return 1;
    }
    fw_bringup_teardown(fd, st);
    hlthunk_close(fd);
    printf("[FWB %s] steps 0x%x %s\n", r.rc == 0 ? "PASS" : "FAIL", r.steps,
           r.rc == 0 ? "completed" : "failed");
    return r.rc;
}

// P1a: host memory the TPCs can read. `hlthunk_host_memory_map` pins a host
// range into the device MMU and returns a VA for descriptors. The rung maps
// aligned and deliberately unaligned host buffers, runs add_f32 with one and
// then both operands in host memory, times map/unmap, and streams a large
// host buffer through the kernel to measure the PCIe read rate — the ceiling
// for a host-resident KV cache.
//   GAUDI_HOSTMAP_MB    streamed buffer size (default 4)
//   GAUDI_HOSTMAP_RUNS  timed launches (default 50)
int rung_host_map() {
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr) {
        printf("[HOSTMAP FAIL] no hlthunk launcher\n");
        return 1;
    }
    const int fd = l->device_fd();
    if (fd < 0) {
        printf("[HOSTMAP FAIL] launcher has no fd\n");
        return 1;
    }
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        printf("[HOSTMAP FAIL] session\n");
        return 1;
    }

    static constexpr uint32_t N = 4096;
    float a[N], b[N], ref[N];
    for (uint32_t i = 0; i < N; i++) {
        a[i]   = (float) i * 0.5f;
        b[i]   = (float) (N - i) * 0.25f;
        ref[i] = a[i] + b[i];
    }

    void * a_host = nullptr;
    void * b_host = nullptr;
    if (posix_memalign(&a_host, 256, sizeof(a)) != 0 ||
        posix_memalign(&b_host, 256, sizeof(b)) != 0) {
        printf("[HOSTMAP FAIL] host alloc\n");
        return 1;
    }
    memcpy(a_host, a, sizeof(a));
    memcpy(b_host, b, sizeof(b));

    // device side: b (uploaded) and y, one allocation
    const uint64_t h  = hlthunk_device_memory_alloc(fd, sizeof(b) + sizeof(ref), 0, true, false);
    const uint64_t va = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
    if (va == 0) {
        printf("[HOSTMAP FAIL] device alloc\n");
        return 1;
    }
    const uint64_t b_dev = va;
    const uint64_t y_dev = va + sizeof(b);
    if (!sess.copy_h2d(b_dev, b, sizeof(b))) {
        printf("[HOSTMAP FAIL] device upload\n");
        return 1;
    }

    const auto map_t0  = std::chrono::steady_clock::now();
    const uint64_t a_va = gaudi_host_map(fd, a_host, sizeof(a), a_host);
    const auto map_t1  = std::chrono::steady_clock::now();
    const uint64_t b_va = gaudi_host_map(fd, b_host, sizeof(b), b_host);
    if (a_va == 0 || b_va == 0) {
        printf("[HOSTMAP FAIL] host map\n");
        return 1;
    }
    printf("[HOSTMAP INFO] map %u B: va 0x%llx (host %p, %s), %.1f us\n", (unsigned) sizeof(a),
           (unsigned long long) a_va, a_host, a_va == (uint64_t) a_host ? "identity" : "driver VA",
           std::chrono::duration<double, std::micro>(map_t1 - map_t0).count());

    // 1) one operand in host memory, one on the device
    gaudi_launch_desc d = {};
    d.kernel_name     = "ggml_add_f32";
    d.index_space[0]  = (N + 63) / 64;
    d.n_inputs        = 2;
    d.n_outputs       = 1;
    d.tensors[0]      = { a_va, { N, 0, 0, 0, 0 }, 4, {} };
    d.tensors[1]      = { b_dev, { N, 0, 0, 0, 0 }, 4, {} };
    d.tensors[2]      = { y_dev, { N, 0, 0, 0, 0 }, 4, {} };
    if (l->launch(d) != 0) {
        printf("[HOSTMAP FAIL] launch (host A)\n");
        return 1;
    }
    if (on_stub()) {
        printf("[HOSTMAP PASS] (stub: identity mapping, launch journaled)\n");
        gaudi_host_unmap(a_host);
        gaudi_host_unmap(b_host);
        return 0;
    }

    float    y[N] = {};
    uint32_t bad  = 0;
    if (!sess.copy_d2h(y, y_dev, sizeof(y))) {
        printf("[HOSTMAP FAIL] result download\n");
        return 1;
    }
    for (uint32_t i = 0; i < N; i++) {
        if (y[i] != ref[i]) {
            if (bad < 4) {
                printf("  host-A y[%u]=%f ref=%f\n", i, (double) y[i], (double) ref[i]);
            }
            bad++;
        }
    }
    if (bad != 0) {
        printf("[HOSTMAP FAIL] host A: %u/%u mismatches\n", bad, N);
        return 1;
    }
    printf("[HOSTMAP PASS] add_f32 read a host operand, %u/%u exact\n", N, N);

    // 2) both operands in host memory
    d.tensors[1] = { b_va, { N, 0, 0, 0, 0 }, 4, {} };
    if (l->launch(d) != 0) {
        printf("[HOSTMAP FAIL] launch (host A+B)\n");
        return 1;
    }
    memset(y, 0, sizeof(y));
    if (!sess.copy_d2h(y, y_dev, sizeof(y))) {
        printf("[HOSTMAP FAIL] result download (A+B)\n");
        return 1;
    }
    bad = 0;
    for (uint32_t i = 0; i < N; i++) {
        if (y[i] != ref[i]) {
            bad++;
        }
    }
    if (bad != 0) {
        printf("[HOSTMAP FAIL] host A+B: %u/%u mismatches\n", bad, N);
        return 1;
    }
    printf("[HOSTMAP PASS] add_f32 read both host operands, %u/%u exact\n", N, N);

    // 3) a deliberately unaligned mapping (the KMD may require page granularity)
    {
        void * raw = nullptr;
        if (posix_memalign(&raw, 256, sizeof(a) + 64) == 0) {
            void *     mis   = (char *) raw + 4;
            const auto t0    = std::chrono::steady_clock::now();
            const uint64_t m = gaudi_host_map(fd, mis, sizeof(a), mis);
            const auto t1    = std::chrono::steady_clock::now();
            printf("[HOSTMAP %s] unaligned (+4) map: %s, %.1f us\n", m != 0 ? "INFO" : "FAIL",
                   m != 0 ? "accepted" : "rejected", std::chrono::duration<double, std::micro>(t1 - t0).count());
            if (m != 0) {
                gaudi_host_unmap((char *) raw + 4);
            }
            free(raw);
        }
    }

    // 4) stream rate: both operands host-resident, output device-resident
    {
        size_t   bytes = 4u << 20;
        uint32_t runs  = 50;
        if (const char * v = getenv("GAUDI_HOSTMAP_MB"); v != nullptr && v[0] != '\0') {
            bytes = (size_t) strtoul(v, nullptr, 0) << 20;
        }
        if (const char * v = getenv("GAUDI_HOSTMAP_RUNS"); v != nullptr && v[0] != '\0') {
            runs = (uint32_t) strtoul(v, nullptr, 0);
        }
        const uint32_t n = (uint32_t) (bytes / sizeof(float));
        void *         p = nullptr;
        if (posix_memalign(&p, 256, bytes) != 0) {
            printf("[HOSTMAP FAIL] stream buffer\n");
            return 1;
        }
        float * fp = (float *) p;
        for (uint32_t i = 0; i < n; i++) {
            fp[i] = (float) (i & 0x3ff) * 0.25f;
        }
        const uint64_t sh  = hlthunk_device_memory_alloc(fd, bytes, 0, true, false);
        const uint64_t sy  = sh != 0 ? hlthunk_device_memory_map(fd, sh, 0) : 0;
        const uint64_t sp  = gaudi_host_map(fd, p, bytes, p);
        if (sy == 0 || sp == 0) {
            printf("[HOSTMAP FAIL] stream alloc/map\n");
            return 1;
        }
        gaudi_launch_desc s = {};
        s.kernel_name     = "ggml_add_f32";
        s.index_space[0]  = (n + 63) / 64;
        s.n_inputs        = 2;
        s.n_outputs       = 1;
        s.tensors[0]      = { sp, { n, 0, 0, 0, 0 }, 4, {} };
        s.tensors[1]      = { sp, { n, 0, 0, 0, 0 }, 4, {} };
        s.tensors[2]      = { sy, { n, 0, 0, 0, 0 }, 4, {} };
        for (uint32_t i = 0; i < 5 && runs > 0; i++) {
            l->launch(s);  // warm up
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < runs; i++) {
            if (l->launch(s) != 0) {
                printf("[HOSTMAP FAIL] stream launch %u\n", i);
                return 1;
            }
        }
        l->synchronize();
        const auto   t1    = std::chrono::steady_clock::now();
        const double secs  = std::chrono::duration<double>(t1 - t0).count();
        const double gbps  = runs > 0 ? (2.0 * bytes * runs) / secs / 1e9 : 0.0;
        printf("[HOSTMAP INFO] stream: %u B x2 operands, %u runs, %.1f us/launch, %.1f GB/s host-read\n",
               (unsigned) bytes, runs, runs > 0 ? secs * 1e6 / runs : 0.0, gbps);
        printf("[HOSTMAP PASS] host-mapped operands at %.1f GB/s\n", gbps);
        gaudi_host_unmap(p);
        free(p);
        hlthunk_memory_unmap(fd, sy);
        hlthunk_device_memory_free(fd, sh);
    }

    gaudi_host_unmap(a_host);
    gaudi_host_unmap(b_host);
    hlthunk_memory_unmap(fd, va);
    hlthunk_device_memory_free(fd, h);
    free(a_host);
    free(b_host);
    return 0;
}

// poll_gate (h216) — the S12 host→TPC mailbox wake probe: does a TPC's cached
// scalar load observe a host-mapped write, and what does the wake cost?
//
// The rungs split the two halves: host_map maps a host page but runs add_f32
// through the production launcher; tpc_launch loads a path ELF but has no
// host-mapped operand. This rung does both with the h213 scratch kernel
// (dev/tmp_h213/s12_poll_exit_gaudi2.c, kept as a PATH ELF — no registration):
//
//   main(tensor flag, tensor out)      flag = the host page, out = a device word
//     repeat: cache_invalidate(SW_D); v = s_i32_ld_g(flag); if (v == 1) break
//     (cap 1<<30) -> s_i32_st_g(out, v)
//
// Descriptor: tensors[0] = flag (the hlthunk-mapped host VA, 1 x i32),
// tensors[1] = out (device memory, 1 x i32); the sync object adds 1 to the
// dcore's SM SOB when the descriptor retires — so_signal card-proved that the
// engine's retire write lands there, and READBLOCK is the only host read path
// for SM space, so that SOB is the completion observable.
//
//   control arm  flag = 1 before the launch (a normal launch): proves the path
//                (ELF, descriptor, host-aperture read, SOB increment) and
//                gives the launch-cost floor with the same instrument
//   wake arm     flag = 0; the host sleeps a measured interval, stores 1, and
//                the time to SOB == 1 is the wake. `out`, read back after the
//                CS retires, must be 1: the exit store carries the host's
//                value, which is falsifier A's gate (h216 plan)
//
// The instrument's resolution is one READBLOCK sample; the rung measures that
// cadence on an idle device first, so a wake below it is reported as
// unresolvable rather than as a small number.
//
// A poll that never exits is the risk: the host wall-clock timeout fires, the
// rung stores 1 to release it and waits a bounded time. If the CS still does
// not retire the mapping and the fd are deliberately NOT torn down (an unmap
// under a live TPC load faults the card; an fd close resets the device, ~40 s
// recovery) — falsifier C.
//
//   GAUDI_TPC_TEXT        poll ELF (the tpc_launch/s11_kernel_path override;
//                         default kernels/s12_poll_exit_gaudi2.o)
//   GAUDI_POLL_ARM        both (default) | control | wake
//   GAUDI_POLL_DELAY_US   host sleep between the async submit and the store
//                         (default 2000)
//   GAUDI_POLL_TIMEOUT_US wall-clock budget for the SOB to move after the
//                         store (default 2000000)
//   GAUDI_POLL_RELEASE_US after a timeout: store 1, then wait this long for the
//                         CS to retire (default 3000000)
//   GAUDI_POLL_REPS       launches per arm (default 3)
//   GAUDI_POLL_OUT_DRAM   1 = allocate `out` in device HBM instead of SRAM
//   GAUDI_POLL_SOB        SOB slot override (default: the process SM pool)
static double poll_median(std::vector<double> v) {
    if (v.empty()) {
        return -1.0;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int rung_poll_gate() {
    if (on_stub()) {
        // the stub journals packets and models no TPC scalar path, so there is
        // nothing here to assert about device state
        printf("[POLL SKIP] card-only probe (the stub has no TPC engine); run on the card\n");
        return 0;
    }

    char                 path[640];
    tpc_elf              poll_k;
    std::vector<uint8_t> poll_elf;  // tpc_binary views into this: keep it alive
    s11_kernel_path("GAUDI_TPC_TEXT", "s12_poll_exit_gaudi2.o", path, sizeof(path));
    if (!s11_load_elf(path, poll_elf, poll_k)) {
        return 1;
    }
    if (poll_k.tpc_binary_size == 0 || poll_k.tpc_binary_size > 0x8000) {
        printf("[POLL FAIL] .text %u B does not fit the 0x8000 kernel slot\n", poll_k.tpc_binary_size);
        return 1;
    }

    const char * arm_env = getenv("GAUDI_POLL_ARM");
    const std::string arm = (arm_env != nullptr && arm_env[0] != '\0') ? arm_env : "both";
    if (arm != "both" && arm != "control" && arm != "wake") {
        printf("[POLL FAIL] bad GAUDI_POLL_ARM '%s' (both | control | wake)\n", arm.c_str());
        return 1;
    }
    const uint32_t reps       = gemv_env_u32("GAUDI_POLL_REPS", 3);
    const uint32_t delay_us   = gemv_env_u32("GAUDI_POLL_DELAY_US", 2000);
    const uint64_t timeout_us = gemv_env_u32("GAUDI_POLL_TIMEOUT_US", 2000000);
    const uint64_t release_us = gemv_env_u32("GAUDI_POLL_RELEASE_US", 3000000);
    const bool     out_dram   = gemv_env_u32("GAUDI_POLL_OUT_DRAM", 0) != 0;

    const uint32_t qid   = g_qid_override ? g_qid_override : 20u;  // dcore0/TPC0 (tpc_launch's)
    const uint32_t dcore = gaudi2_qid_dcore(qid);
    if (dcore > 3) {
        printf("[POLL FAIL] qid %u has no dcore SM\n", qid);
        return 1;
    }

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[POLL FAIL] open\n");
        return 1;
    }
    hlthunk_session s;
    if (!s.attach(fd)) {
        printf("[POLL FAIL] session attach\n");
        hlthunk_close(fd);
        return 1;
    }
    // raw CBs on a device whose FW is absent: the sched-ARC envelope faults
    // with these SM addresses (fence_multi/so_signal convention)
    setenv("GAUDI_SUBMIT", "legacy", 1);

    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[POLL FAIL] hw_ip\n");
        hlthunk_close(fd);
        return 1;
    }
    const uint64_t sram = hw.sram_base_address;

    // One host page, mapped into the device MMU by hlthunk_host_memory_map
    // through the shared helper (which also carries the page-alignment retry
    // that host_map's unaligned arm proved the KMD needs).
    void * page = nullptr;
    if (posix_memalign(&page, 4096, 4096) != 0 || page == nullptr) {
        printf("[POLL FAIL] host page\n");
        hlthunk_close(fd);
        return 1;
    }
    memset(page, 0, 4096);
    const uint64_t flag_va = gaudi_host_map(fd, page, 4096, page);
    if (flag_va == 0) {
        printf("[POLL FAIL] host map\n");
        free(page);
        hlthunk_close(fd);
        return 1;
    }
    printf("[POLL INFO] host page %p -> va 0x%llx (%s)\n", page, (unsigned long long) flag_va,
           flag_va == (uint64_t) (uintptr_t) page ? "identity" : "driver VA");

    // device `out` word: SRAM by default (so_signal's store target), HBM opt-in
    uint64_t out_va = sram + 0x10000;
    uint64_t out_h  = 0;
    if (out_dram) {
        out_h  = hlthunk_device_memory_alloc(fd, 64, 0, true, false);
        out_va = out_h != 0 ? hlthunk_device_memory_map(fd, out_h, 0) : 0;
        if (out_va == 0) {
            printf("[POLL FAIL] HBM alloc for out\n");
            gaudi_host_unmap(page);
            free(page);
            hlthunk_close(fd);
            return 1;
        }
    }
    const uint64_t k_va      = sram + 0x00000;
    const uint64_t cb_reset  = sram + 0x20000;
    const uint64_t cb_launch = sram + 0x24000;

    // completion SOB: a slot from the process SM pool (a raw id may belong to
    // the driver's own completion machinery)
    uint32_t so_slot = 0;
    const char * so_env = getenv("GAUDI_POLL_SOB");
    if (so_env != nullptr && so_env[0] != '\0') {
        so_slot = (uint32_t) strtoul(so_env, nullptr, 0) & 0x1FF;
    } else {
        smsync::sm_ids & pool = smsync::sm_ids::instance();
        if (!pool.ensure(fd, dcore, &hw)) {
            printf("[POLL FAIL] SM id pool dcore %u\n", dcore);
            gaudi_host_unmap(page);
            free(page);
            hlthunk_close(fd);
            return 1;
        }
        so_slot = pool.acquire(dcore, 1).sob;
    }
    // desc.so.addr is the 32-bit QMAN SO offset; the absolute SM window it
    // names is 0x1000007F | that offset (so_signal/README §S26 addr notes)
    constexpr uint64_t SM_LOW = 0x1000007F00000000ull;
    const uint32_t     so_off = gaudi_so_addr(dcore, so_slot);
    const uint64_t     so_abs = SM_LOW | (uint64_t) so_off;
    printf("[POLL INFO] qid %u dcore %u; SO slot %u off 0x%08x -> 0x%llx; kernel %s .text %u B\n",
           qid, dcore, so_slot, so_off, (unsigned long long) so_abs, poll_k.kernel_name.c_str(),
           poll_k.tpc_binary_size);

    // ---- descriptors and CBs ----
    tpc::desc d = {};
    d.tensors[0] = tpc::make_tensor_1d(flag_va, 1, 4);  // flag: the HOST page
    d.tensors[1] = tpc::make_tensor_1d(out_va, 1, 4);   // out: the device word
    d.so.message = 0x80000001u;  // add 1 on retire (so_signal's card-proven form)
    d.so.addr    = so_off;
    d.k.kernel_base_lo = (uint32_t) (k_va & 0xFFFFFFFFu);
    d.k.kernel_base_hi = (uint32_t) (k_va >> 32);
    d.k.tid[0][0]      = 0;
    d.k.tid[0][1]      = 1;  // ONE work item: one TPC thread polls
    d.k.kernel_config  = tpc::default_kernel_config(0);
    d.k.kernel_id      = 0;

    cb::builder launch_cb;
    tpc::build_program(launch_cb, d, k_va, nullptr, /*pulses*/ 0, /*exec_eng_barrier*/ true);
    launch_cb.align_to(64);

    // SOB reset: two msg_long writes, submitted and WAITED separately so a
    // stale value from the previous arm cannot be read as this arm's completion
    cb::builder reset_cb;
    reset_cb.msg_long(so_abs, sm_objs::SOB_LONG_RESET, cb::barrier::none);
    reset_cb.msg_long(so_abs, 0, cb::barrier::none);
    reset_cb.align_to(4096);  // smoke's rule: the QMAN never fetches a short CB

    if (g_dump) {
        printf("%s", tpc::desc_dump(d, 2, "s12_poll_exit").c_str());
        dump_cb("poll_launch", launch_cb.bytes().data(), launch_cb.bytes().size());
        dump_cb("poll_reset", reset_cb.bytes().data(), reset_cb.bytes().size());
    }

    const int32_t zero_word = 0;
    bool ok = sram_write(fd, s, k_va, poll_k.tpc_binary, poll_k.tpc_binary_size, "kernel") &&
              sram_write(fd, s, out_va, &zero_word, sizeof(zero_word), "out") &&
              sram_write(fd, s, cb_reset, reset_cb.bytes().data(), reset_cb.bytes().size(), "cb_reset") &&
              sram_write(fd, s, cb_launch, launch_cb.bytes().data(), launch_cb.bytes().size(), "cb_launch");
    if (!ok) {
        printf("[POLL FAIL] staging\n");
        gaudi_host_unmap(page);
        free(page);
        if (out_dram) {
            hlthunk_memory_unmap(fd, out_va);
            hlthunk_device_memory_free(fd, out_h);
        }
        hlthunk_close(fd);
        return 1;
    }
    // the CB is what the QMAN executes: a zeroed one yields kernel_base = 0 and
    // the TPC dies in tpc_illegal_instruction / ECC at 0 (s11's readback gate)
    {
        std::vector<uint8_t> back(poll_k.tpc_binary_size, 0);
        if (!sram_read(fd, s, k_va, back.data(), back.size()) ||
            memcmp(back.data(), poll_k.tpc_binary, back.size()) != 0) {
            printf("[POLL FAIL] kernel .text at 0x%llx does not read back\n", (unsigned long long) k_va);
            gaudi_host_unmap(page);
            free(page);
            if (out_dram) {
                hlthunk_memory_unmap(fd, out_va);
                hlthunk_device_memory_free(fd, out_h);
            }
            hlthunk_close(fd);
            return 1;
        }
        std::vector<uint8_t> cbk(launch_cb.bytes().size(), 0);
        if (!sram_read(fd, s, cb_launch, cbk.data(), cbk.size()) ||
            memcmp(cbk.data(), launch_cb.bytes().data(), cbk.size()) != 0) {
            printf("[POLL FAIL] launch CB at 0x%llx does not read back\n", (unsigned long long) cb_launch);
            gaudi_host_unmap(page);
            free(page);
            if (out_dram) {
                hlthunk_memory_unmap(fd, out_va);
                hlthunk_device_memory_free(fd, out_h);
            }
            hlthunk_close(fd);
            return 1;
        }
    }

    const uint32_t reset_size  = (uint32_t) reset_cb.bytes().size();
    const uint32_t launch_size = (uint32_t) launch_cb.bytes().size();

    // ---- instrument cadence: the SOB is only readable through READBLOCK, so
    // the wake's resolution is one sample. Measure it on the idle device. ----
    double so_cadence = 0.0;
    {
        constexpr uint32_t CAL_N = 200;
        uint32_t           warm  = 0;
        const auto         tc0   = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < CAL_N; i++) {
            gaudi_cfg_read(fd, so_abs, &warm);
        }
        so_cadence = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0)
                         .count() /
                     CAL_N;
        printf("[POLL INFO] SOB read cadence %.2f us/sample (n=%u, SET_MODE+READBLOCK); initial "
               "0x%08x\n", so_cadence, CAL_N, warm);
    }

    const auto so_reset = [&]() -> bool {
        const uint64_t seq  = s.submit_at(cb_reset, reset_size, qid);
        uint32_t       st   = 0;
        const bool     done = seq != 0 && s.wait(seq, g_timeout_us, &st);
        uint32_t       v    = 0xFFFFFFFFu;
        const bool     rb   = gaudi_cfg_read(fd, so_abs, &v);
        const bool     zero = done && rb && v == 0;
        printf("[POLL INFO] SO reset: seq %llu status %u, SO 0x%llx reads 0x%08x%s\n",
               (unsigned long long) seq, st, (unsigned long long) so_abs, rb ? v : 0,
               !done ? " [CS not retired]" : (!rb ? " [read failed]" : ""));
        return zero;
    };

    // time from t0 to SOB >= 1; -1 = the budget expired
    const auto poll_so = [&](std::chrono::steady_clock::time_point t0, uint64_t budget_us,
                             uint64_t * samples) -> double {
        for (;;) {
            uint32_t v = 0;
            if (samples != nullptr) {
                (*samples)++;
            }
            if (gaudi_cfg_read(fd, so_abs, &v) && v >= 1u) {
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                    .count();
            }
            if ((uint64_t) std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count() >= budget_us) {
                return -1.0;
            }
        }
    };

    struct arm_result {
        double   launch_us = -1.0;  // control: submit -> SOB == 1
        double   wake_us   = -1.0;  // wake: store -> SOB == 1 (-1 = never)
        double   delay_us  = -1.0;  // wake: submit -> store (measured sleep)
        uint32_t out       = 0xFFFFFFFFu;
        bool     released  = false;  // the timeout path stored 1 to release the poll
        bool     observed  = false;  // the exit store carried the host's 1
        bool     completed = false;  // the CS retired
        bool     timeout   = false;  // the SOB did not move inside the budget
    };

    bool wedged = false;
    const auto run_arm = [&](bool preset, uint64_t * samples) -> arm_result {
        arm_result r;
        memset(page, 0, 4096);
        if (preset) {
            ((volatile int32_t *) page)[0] = 1;  // a normal launch: the kernel exits at once
        }
        if (!so_reset()) {
            r.timeout = true;
            return r;
        }
        if (!sram_write(fd, s, out_va, &zero_word, sizeof(zero_word), "out")) {
            r.timeout = true;
            return r;
        }

        const auto     t_submit = std::chrono::steady_clock::now();
        const uint64_t seq      = s.submit_at(cb_launch, launch_size, qid);
        if (seq == 0) {
            printf("[POLL FAIL] launch submit (%s arm)\n", preset ? "control" : "wake");
            r.timeout = true;
            return r;
        }

        double elapsed = -1.0;
        if (preset) {
            elapsed       = poll_so(t_submit, timeout_us, samples);
            r.launch_us   = elapsed;
            r.timeout     = elapsed < 0.0;
        } else {
            usleep((useconds_t) delay_us);
            const auto t_store = std::chrono::steady_clock::now();
            r.delay_us         = std::chrono::duration<double, std::micro>(t_store - t_submit).count();
            ((volatile int32_t *) page)[0] = 1;  // THE WAKE
            elapsed   = poll_so(t_store, timeout_us, samples);
            r.wake_us = elapsed;
            if (elapsed < 0.0) {
                // release the poll so a coherence failure cannot wedge the queue
                // for the kernel's whole 1<<30 cap
                r.timeout  = true;
                r.released = true;
                printf("[POLL WARN] wake: SO did not move within %llu us; storing 1 to release the "
                       "poll and waiting %llu us\n", (unsigned long long) timeout_us,
                       (unsigned long long) release_us);
                ((volatile int32_t *) page)[0] = 1;
                const double after = poll_so(std::chrono::steady_clock::now(), release_us, samples);
                // the second store's latency is NOT the wake: keep the budget as a
                // LOWER BOUND so a released rep can never read as a small number
                r.wake_us = after >= 0.0 ? (double) timeout_us : -1.0;
                printf("[POLL INFO] release poll: SO moved after %.2f us of the release store%s\n",
                       after, after >= 0.0 ? "" : " (never)");
            }
        }

        if (!preset && r.wake_us < 0.0) {
            // still no completion: leave everything armed (see the header)
            wedged = true;
            printf("[POLL RESULT] arm=wake out=unknown completed=0 (the CS never retired)\n");
            return r;
        }

        uint32_t       st = 0;
        r.completed       = s.wait(seq, g_timeout_us, &st);
        uint32_t v        = 0xFFFFFFFFu;
        if (sram_read(fd, s, out_va, &v, sizeof(v))) {
            r.out = v;
        }
        r.observed = r.out == 1u;  // the gate: the exit store carries the host's 1
        printf("[POLL RESULT] arm=%s out=%d so=1 status=%u completed=%d observed=%d\n",
               preset ? "control" : "wake", r.out == 0xFFFFFFFFu ? -1 : (int) r.out, st,
               r.completed ? 1 : 0, r.observed ? 1 : 0);
        return r;
    };

    // ---- arms: control first (an unproven launch never gets to write the SM) ----
    std::vector<arm_result> ctrl, wake;
    int                     rc = 0;
    if (arm == "both" || arm == "control") {
        for (uint32_t i = 0; i < reps; i++) {
            arm_result r = run_arm(true, nullptr);
            ctrl.push_back(r);
            printf("[POLL RESULT] arm=control rep=%u launch_us=%.2f out=%d\n", i, r.launch_us,
                   r.out == 0xFFFFFFFFu ? -1 : (int) r.out);
            if (!r.observed) {
                rc = 1;
            }
            if (wedged || r.timeout) {
                break;
            }
        }
    }

    bool ctrl_ok   = true;
    bool wake_ran  = false;
    bool wake_ok   = true;
    bool wake_timed_out = false;
    for (const auto & r : ctrl) {
        ctrl_ok = ctrl_ok && r.observed;
    }

    if (arm == "wake" || (arm == "both" && ctrl_ok && !wedged)) {
        for (uint32_t i = 0; i < reps; i++) {
            arm_result r = run_arm(false, nullptr);
            wake.push_back(r);
            wake_ran = true;
            printf("[POLL RESULT] arm=wake rep=%u delay_us=%.2f wake_us=%.2f released=%d out=%d "
                   "observed=%d\n", i, r.delay_us, r.wake_us, r.released ? 1 : 0,
                   r.out == 0xFFFFFFFFu ? -1 : (int) r.out, r.observed ? 1 : 0);
            if (!r.observed) {
                wake_ok = false;
            }
            if (r.timeout) {
                wake_timed_out = true;
            }
            if (wedged || r.timeout) {
                break;
            }
        }
        if (ctrl.empty()) {
            printf("[POLL WARN] no control launch in this process: the wake is not attributable "
                   "(the plan's control is the same kernel with the flag pre-set)\n");
        }
    } else if (arm == "both") {
        printf("[POLL WARN] control arm failed: the wake arm is skipped (an unattributed result is "
               "a rumour)\n");
        wake_ok = false;
    }

    // ---- verdict ----
    std::vector<double> launch_v, wake_v, delay_v;
    for (const auto & r : ctrl) {
        if (r.launch_us >= 0.0) {
            launch_v.push_back(r.launch_us);
        }
    }
    for (const auto & r : wake) {
        if (r.wake_us >= 0.0) {
            wake_v.push_back(r.wake_us);
        }
        if (r.delay_us >= 0.0) {
            delay_v.push_back(r.delay_us);
        }
    }
    const double launch_med = poll_median(launch_v);
    const double wake_med   = poll_median(wake_v);
    const double delay_med  = poll_median(delay_v);
    printf("[POLL SUMMARY] control launch median %.2f us (n=%zu); wake median %.2f us (n=%zu), "
           "host sleep before the store %.2f us; control_ok=%d wake_ok=%d\n", launch_med,
           launch_v.size(), wake_med, wake_v.size(), delay_med, ctrl_ok ? 1 : 0, wake_ok ? 1 : 0);

    if (wedged) {
        printf("[POLL VERDICT] FALSIFIER C (safety): the poll did not exit inside its host budget "
               "even after a release store — the queue is armed, one reset is expected\n");
        rc = 1;
    } else if (!ctrl_ok) {
        printf("[POLL VERDICT] INCONCLUSIVE: the control launch did not retire with out == 1, so the "
               "launch path (descriptor or host-aperture operand) is unproven\n");
        rc = 1;
    } else if (!wake_ran) {
        printf("[POLL VERDICT] CONTROL ONLY: the launch path is proven (out == 1, SOB moved); the "
               "wake arm did not run (GAUDI_POLL_ARM=control)\n");
    } else if (!wake_ok) {
        printf("[POLL VERDICT] FALSIFIER A (coherence): the TPC never observed the host write (the "
               "exit store did not carry 1); S12 is not expressible through this path\n");
        rc = 1;
    } else {
        // the plan's cost bar: the per-chunk dispatch the persistent form replaces (0.15 us, h29)
        const bool below_bar = wake_med >= 0.0 && wake_med < 0.15;
        printf("[POLL VERDICT] COHERENT%s: the host write was observed (out == 1 on every wake "
               "rep); wake %.2f us vs control launch %.2f us -> %s\n", ctrl.empty() ? " (UNATTRIBUTED)" : "",
               wake_med, launch_med,
               below_bar ? "below the 0.15 us/chunk bar"
                         : "FALSIFIER B (cost): not below the 0.15 us/chunk dispatch it replaces");
        if (wake_timed_out) {
            printf("[POLL INFO] at least one wake rep needed the release store: the write landed "
                   "after the host budget, so that wake_us is a lower bound, not the latency\n");
        }
        printf("[POLL INFO] instrument: SOB sample cadence %.2f us; %s\n", so_cadence,
               (wake_med >= 0.0 && wake_med < so_cadence)
                   ? "the wake is BELOW one sample -- that number is a cadence bound, not a "
                     "resolution; a host-store observable is the sharper next step"
                   : "the wake is above one sample");
    }

    // ---- teardown ----
    if (!wedged) {
        so_reset();  // leave the SM word at 0 for the next process
        gaudi_host_unmap(page);
        free(page);
        if (out_dram) {
            hlthunk_memory_unmap(fd, out_va);
            hlthunk_device_memory_free(fd, out_h);
        }
        hlthunk_close(fd);
    } else {
        printf("[POLL WARN] the poll is still armed: the host mapping, the SRAM kernel and the fd "
               "are deliberately NOT torn down (an unmap under a live TPC load faults the card; an "
               "fd close resets the device, ~40 s recovery)\n");
    }
    return rc;
}

// h60: the FW fields arm 2 reads from the scal stream (gaudi-scal-stream.cpp
// refresh_fw), read straight from scheduler ARC0's DCCM — the core whose
// DCCM0 + ACP carry the stream ring. Core 0 is scal's compute_media scheduler
// and the default GAUDI_FW_SCHED_ALL=1 set includes it. Entering debug mode is
// refcounted per fd, so the balanced enter/release cannot disturb a holder.
void mme_print_fw_state(const char * tag, int fd) {
    uint32_t    w[6] = {};
    std::string err;
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("%s: debug mode unavailable\n", tag);
        return;
    }
    const bool ok = scal_init_read_dccm(fd, CPU_ID_SCHED_ARC0, SCHED_REG_CANARY, w, sizeof(w), &err);
    gaudi_sched_arc_debug_mode_release(fd);
    if (!ok) {
        printf("%s: dccm read failed (%s)\n", tag, err.c_str());
        return;
    }
    // w = canary, heartbeat, sched_type, last_so_set, assert, exception
    printf("%s: canary=0x%08x hb=%u sched_type=%u assert=0x%x exc=0x%x init_complete=%d\n", tag, w[0],
           w[1], w[2], w[4], w[5], w[0] == SCAL_INIT_COMPLETED ? 1 : 0);
}

// mme_hello_mul — M6 item 0: one MME descriptor + command pair on
// DCORE0_MME_0_0 (qid 16), with the engine ARC FW absent.
//
// Question (h48): M7 proved the *queue* (a NOP CB on qid 16 retires status 0).
// This rung asks whether the *engine* executes a descriptor + command pair and
// produces the right numbers.
//
// Placement — pinned from source, not guessed:
//   * MME_CTRL_LO block base 0x1000007FFC0CB000 (gaudi2_blocks.h,
//     mmDCORE0_MME_CTRL_LO_BASE). The QMAN engine-cfg window addresses the
//     block by the low 16 bits of that absolute address — the same convention
//     gaudi-tpc-desc.h documents for the TPC (0xB000 + offsetof(block_tpc, f)),
//     and the one the vendor's own G2 client applies to the MME:
//     addTclSeq((cmd.reg_offset + getMmeCtrlBase()) & 0xFFFF, ...)
//     (mme_verification/common/mme_user.cpp:684; getMmeCtrlBase() is
//     mmDCORE0_MME_CTRL_LO_BASE in gaudi2_mme_user.cpp).
//   * MmeDescWrapper = { uint32 status; MmeCmd cmd; Desc desc; } (specs/gaudi2/
//     mme.h) → status +0x000 (0xB000), command +0x004 (0xB004), descriptor
//     +0x008 (0xB008). The plan's "+0x300 command / 656 B descriptor" is the
//     G3 placement; G2 is 728 B (0x2D8) with the command at +0x004.
//   * The descriptor is Gaudi2::Mme::Desc field for field (same header,
//     pack(push,4), so the byte offsets are exact): base addresses 0x000/0x008/
//     0x010/0x018, brains 0x020, header 0x028, EU routing 0x030, tensor A/B/
//     Cout at 0x038/0x090/0x0E8 (88 B each), sync object 0x140, aguIn 0x154
//     (10 x 20 B), spatial 0x21C/0x220, aguOut 0x224 (4 x 20 B), spatial 0x274,
//     conv 0x278, outer loop 0x284, rate limiter 0x294, wkldID 0x2D4.
//
// Shape: the plan's literal 4x4x4 cannot satisfy the AGU port geometry
// (spatialSizeMinus1A = dimW/aPortsNr - 1 underflows for aPortsNr = 8), so the
// rung runs the vendor's hard-coded G2 GEMM template (dimK 256 x dimC 256 x
// dimW 512, mme/src/gaudi2/mme_descriptor_generator.cpp:createHardcodedDesc)
// and makes the reference hand-checkable instead of the shape tiny:
//   A = 3.0 everywhere, B = 2.0 everywhere  ⇒  every C[w][k] = sum of 256
//   products of 3*2 = 1536.0 exactly (fp16/bf16 both hold small integers
//   exactly, and 1536 < 2048). The 4x4 tile C[0..3][0..3] is printed against
//   that number and the whole Cout buffer is counted against it.
//
// Two steps, so a wrong descriptor cannot masquerade as an absent engine:
//   step 1  a nullDesc command (MmeCmd.nullDesc — "MME will only send syncObject
//           to signal"): only the sync object is programmed. Does a command
//           retire at all?
//   step 2  the real descriptor + a normal command (0x3FF). Does a multiply land?
// h52 changes one descriptor field: the sync object's so0Addr (+0x144) now
// names an index inside the MME HAL's [0x28D, 0x2000) range (SOB_ID below), and
// both steps plus the host monitor watch that same word. Step 2 is gated on
// step 1 having retired and the device still answering, because the null arm's
// signalMask0 = 0 cannot signal by construction. One diagnostic state per run.
//
// Completion: the descriptor's sync object is a dcore0 SOB (low 32 bits,
// 0xFC100000 + sob*4); an armed monitor on the same dcore (S9 — qid 16 and the
// arming qid are both dcore0) writes a payload word the host polls. The monitor
// is disarmed and the SOB zeroed before anything is unmapped: an armed monitor
// firing into an unmapped buffer resets the card.
//
// h56 / M8 arm 1 (GAUDI_MME_ARM=1): step 2's CB is replaced by the *same*
// descriptor LBW write + execute command plus one explicit fence-0 increment
// immediate (PACKET_WAIT cycles=0, inc_val=1, id=0) and nothing else — no
// PACKET_FENCE, no eng_barrier, no msg_barrier — so no packet in the CB waits
// on an engine job the MME never declares. The descriptor bytes, the monitor,
// the bounded wait, the readback and the teardown are shared with step 2; the
// readback now runs even when the CB does not retire, so one card run answers
// retires / fence / output together. Note on the packet: scal's own
// FenceIncImmediatePkt is a 4-byte scheduler-ring command (libscal.so
// @0x1e61d0: `((id & 0x3f) << 16) | 4`) whose opcode lives in bits 0..5; a
// QMAN CB carries 64-bit packets with the id in bits 56..60, so that command
// cannot be placed in this CB. The QMAN packet with the same effect — add
// inc_val to CP_FENCE<id>_CNT with no time delay — is PACKET_WAIT with
// cycles=0 (gaudi-cb.h:142-145); that is what the arm emits. hlthunk has no
// CS abort, so a BUSY arm leaks its CS and FD close resets the device (~40 s);
// that cost is budgeted, and the rung's teardown still runs first.
//
// h56 / M8 arm 2 (GAUDI_MME_ARM=2): step 2's descriptor + command CB, byte for
// byte, submitted as a scheduler ECB list through the scal CCB stream instead
// of as a direct-CS chunk on qid 16. That is the stock launcher's shape
// (DispatchComputeEcbListPkt, libscal.so@0x1e7310) and the one variable h55
// left untested. The submit sequence is a local copy of
// gaudi-scal-stream.cpp:gaudi_dispatch_ecb()'s stream branch (that file is
// outside this probe's edit scope), with the engine ARC cpu/group derived from
// the queue (qid 16 -> CPU_ID_MME_QMAN_ARC0 = 31 -> SCHED_GROUP_MME_COMPUTE =
// 0) and a print of the 28-byte ring program so the card log is checkable
// against predicted bytes. The static-desc command carries cmd_type 4
// (`ECB_CMD_STATIC_DESC_V2`), the vendored firmware header's value and our
// encoder's; the shipped libscal.so build writes 5 (`or $0x5,%esi`,
// synapse-launch/disasm/engStaticDescPkt_build.txt:15). Deliberately not a
// runtime switch — the arm must carry the list format we intend.
//
// FW prerequisite: the driver loads no ARC FW, so every scal transport is
// inert until scal's init is replayed; a fresh front-end has the scheduler
// DCCM zeroed and the heartbeat frozen (h3-oracle-notes §14.1). Arm 2
// therefore prints the FW canary/heartbeat/assert before it rings the PI, and
// on a fresh load the expected record is "PI rung, nothing consumed": the arm
// exercises the dispatch surface and the encoder bytes, not the engine. The
// scal-init replay lives in fw_bringup_init() (rung_fw_bringup()'s body, now
// callable on a caller-owned fd); GAUDI_MME_CHAIN=1 runs it on THIS fd right
// after the session attach, so the arm-2 submit has a scheduler consumer (h60
// item 1). Without the chain the log must still say "no scal init in this
// process, expect no consumption". Do not call activate_fw() anywhere (it only
// writes SCAL_INIT_COMPLETED and is valid only on a configured FW).
//
// Knobs: GAUDI_MME_WAIT1_MS / GAUDI_MME_WAIT2_MS (per-step SOB budget,
//        default 200 / 1000), GAUDI_MME_DT (8 = fp16 default, 9 = bf16),
//        GAUDI_MME_ARM (0 = step 2 as built, 1 = M8 arm 1's packet CB,
//        2 = M8 arm 2: the same CB as a scheduler ECB list),
//        GAUDI_MME_CHAIN (1 = run the scal init on this fd first and force
//        arm 2; default off), GAUDI_MME_SCAN (1 = sample the MME QMAN window
//        around the arm-2 submit; h244).
//
// h244: the dcore0/2 MME QMAN register window is the same `+0xA000` window
// rung_m6_dccm now scans (ARC31/32 DCCM base 0x1000007FFC0C0000/0x1000007FFC4C0000)
// and it also carries the MME control block at `+0xB000`. This sampler reads
// the named dwords only — the full-window read is
// `gaudi-bringup m6_dccm` with GAUDI_M6_BLOCK=mme — so an arm-2 run can show
// what the QMAN's CP and CQ actually did with the dispatch.
static void mme_qman_sample(int fd, const char * tag, uint32_t dcore) {
    static const struct {
        uint32_t     off;
        const char * name;
    } regs[] = {
        { 0xB000, "MME_CTRL" },         { 0xB004, "MME_CMD" },
        { 0xA080, "PQ_PI_0" },          { 0xA090, "PQ_CI_0" },
        { 0xA1B0, "CQ_TSIZE_STS_4" },   { 0xA1C4, "CQ_PTR_LO_STS_4" },
        { 0xA368, "CP_STS_0" },         { 0xA378, "CP_STS_4" },
        { 0xA38C, "CP_CUR_INST_LO_4" }, { 0xA3A0, "CP_CUR_INST_HI_4" },
        { 0xA404, "CP_IN_DATA_LO_4" },  { 0xA418, "CP_IN_DATA_HI_4" },
        { 0xA860, "CQ_IFIFO_CI_0" },    { 0xA870, "CQ_IFIFO_CI_4" },
        { 0xA878, "CQ_CTL_CI_0" },      { 0xA888, "CQ_CTL_CI_4" },
    };
    const uint64_t base = 0x1000007FFC0C0000ull + (uint64_t) dcore * 0x200000ull;
    printf("[MME QMAN] %s (dcore%u base 0x%llx):", tag, dcore, (unsigned long long) base);
    for (const auto & r : regs) {
        uint32_t   v  = 0;
        const bool ok = gaudi_cfg_read(fd, base + r.off, &v);
        printf(" %s=0x%08x%s", r.name, v, ok ? "" : "!");
    }
    printf("\n");
    fflush(stdout);
}

// ── MME descriptor builders ────────────────────────────────────────────────
//
// h292: factored verbatim out of rung_mme_hello_mul (the lambdas were pure —
// no captures) so the raw-dispatch rung and its card arm build the same bytes.
// Shape: dimK 256 (output rows) x dimC 256 (contraction) x dimW 512 (output
// columns), fp16 in/out (dtype 8); A all 3.0, B all 2.0 -> every C element is
// 256 MACs of 3*2 = 1536.0. The 88-B tensor record is Gaudi2::Mme::MmeTensorDesc.
constexpr uint32_t DIM_K   = 256u;  // output rows (dense)
constexpr uint32_t DIM_C   = 256u;  // contraction depth
constexpr uint32_t DIM_W   = 512u;  // output columns (spatial)
constexpr uint32_t DESC_DW = 182u;  // 728 B

struct mme_tensor {
    uint32_t valid[5];
    int32_t  loop[5];
    int32_t  roi[4];
    uint32_t spatial[4];
    int32_t  start[4];
};
static_assert(sizeof(mme_tensor) == 88, "Gaudi2::Mme::MmeTensorDesc is 88 B");

// the vendor's G2 sync-object word for a single-MME signal: signalMask0 =
// outer_loop (0x3F) + signalEn0, signalMask1 = outer_loop, color 1 off,
// masterWaitForSlaveFence + slaveSendFence2Master. so0Val/so1Val =
// 0x80000001 (soValue 1, soOp = increment) — mme_code_generation.cpp
// asserts these are the only supported values, and a 0 message cannot be
// observed by any monitor (0 is the post-reset value).
static void mme_put_sync(uint32_t * d, uint32_t sob_addr, bool null_desc) {
    d[0x140 / 4 + 0] = null_desc ? 0x40u : 0x1BF7Fu;
    d[0x140 / 4 + 1] = sob_addr;  // lower 32 bits of the SOB address
    d[0x140 / 4 + 2] = 0x80000001u;
    d[0x140 / 4 + 3] = 0;
    d[0x140 / 4 + 4] = 0x80000001u;
}

static void mme_build_null_desc(uint32_t * d, uint32_t sob_addr) {
    memset(d, 0, DESC_DW * 4);
    // the vendor's nullDesc shape: dw[0] zeroed, then signalEn0 set
    mme_put_sync(d, sob_addr, /*null_desc*/ true);
}

static void mme_build_mul_desc(uint32_t * d, uint64_t a_va, uint64_t b_va, uint64_t c_va,
                               uint32_t sob_addr, uint32_t dtype) {
    memset(d, 0, DESC_DW * 4);
    const auto put64 = [&](uint32_t off, uint64_t v) {
        d[off / 4]     = (uint32_t) (v & 0xFFFFFFFFu);
        d[off / 4 + 1] = (uint32_t) (v >> 32);
    };
    // h54 one-variable probe: the second output store. The engine writes
    // only the even spatial rows from COut0 (w0, w2, ...: 65 536 of
    // 131 072 elements); `createHardcodedDesc`'s second-core offset
    // `cCoreOffset = dimK` (mme_descriptor_generator.cpp:229) is exactly
    // one spatial row, and the AGU walk converts element offsets to bytes
    // with `<< logElementSize` (mme_agu_simulator.cpp:402-406), so COut1
    // names the odd-row half at +DIM_K elements = +512 B (fp16 and bf16
    // are both 2 B). MmeAddress.addr is a byte VA: the generator does
    // `baseAddr += addr` with the tensor's device VA
    // (mme_descriptor_generator_base.cpp:555).
    put64(0x000, c_va + 2ull * DIM_K);  // baseAddrCOut1: odd spatial rows
    put64(0x008, c_va);                 // baseAddrCOut0: even spatial rows
    put64(0x010, a_va);  // baseAddrA
    put64(0x018, b_va);  // baseAddrB

    // brains 0x020: aguA/aguB loopMask 0, aguOut0/1 = conv_loop_2, all
    // master+slave enabled; 0x024: eu/ap enabled, shuffleA = 2 ports
    d[0x020 / 4] = 0xC7C7C0C0u;
    d[0x024 / 4] = 0x0002C7C0u;

    // header 0x028: transA, advanceA, advanceC, aguReadsA = SB0|SB4,
    // aguReadsB = SB2|SB3, doubleAccums, storeEn0, dtype in/out (bits 24-31);
    // 0x02C: swapBaseAndOffset A/Out, partialHeight A = tetris (16),
    // B = conv_loop_3 (8). h54: storeEn1 = header bit 23 (byte 2 bit 7 of
    // _MmeHeader, specs/gaudi2/mme.h:111-112) turns on the COut1 store.
    d[0x028 / 4] = (dtype << 24) | (dtype << 28) | 0x00EC8815u;
    d[0x02C / 4] = 0x08100005u;

    // EU routing 0x030 master / 0x034 slave (SB0/2/3/4 + in0/in1, sb2/3 out)
    d[0x030 / 4] = 0x6F8D807Du;
    d[0x034 / 4] = 0x6B0FC07Du;

    mme_tensor ta{};
    ta.valid[0] = DIM_C;
    ta.valid[1] = DIM_W * DIM_C;
    for (int i = 2; i < 5; i++) {
        ta.valid[i] = ta.valid[i - 1];
    }
    ta.loop[0]    = 0;
    ta.loop[1]    = (int32_t) DIM_C;
    ta.loop[2]    = (int32_t) (DIM_C * DIM_W);
    ta.loop[3]    = ta.loop[2];
    ta.loop[4]    = 0;
    ta.roi[0]     = (int32_t) ta.valid[0];
    ta.roi[1]     = (int32_t) ta.valid[1];
    ta.roi[2]     = (int32_t) ta.roi[1];
    ta.roi[3]     = (int32_t) ta.roi[2];
    ta.spatial[0] = 8 * DIM_C;  // aPortsNr * dimC
    ta.spatial[1] = DIM_C * DIM_W;
    ta.spatial[2] = ta.spatial[1];
    ta.spatial[3] = ta.spatial[1];
    memcpy(&d[0x038 / 4], &ta, sizeof(ta));

    mme_tensor tb{};
    tb.valid[0] = DIM_K;
    tb.valid[1] = DIM_C * DIM_K;
    for (int i = 2; i < 5; i++) {
        tb.valid[i] = tb.valid[i - 1];
    }
    tb.loop[0]    = (int32_t) DIM_K;
    tb.loop[1]    = 0;
    tb.loop[2]    = (int32_t) (DIM_C * DIM_K);
    tb.loop[3]    = tb.loop[2];
    tb.loop[4]    = tb.loop[2];
    tb.roi[0]     = (int32_t) DIM_K;
    tb.roi[1]     = (int32_t) (DIM_C * DIM_K);
    tb.roi[2]     = 1;
    tb.roi[3]     = 1;
    tb.spatial[0] = DIM_K;
    tb.spatial[1] = 1;
    tb.spatial[2] = 1;
    tb.spatial[3] = 1;
    memcpy(&d[0x090 / 4], &tb, sizeof(tb));

    mme_tensor tc{};
    tc.valid[0] = DIM_K;
    tc.valid[1] = DIM_W * DIM_K;
    for (int i = 2; i < 5; i++) {
        tc.valid[i] = tc.valid[1];
    }
    tc.loop[0] = (int32_t) DIM_K;
    tc.loop[1] = 0;
    tc.loop[2] = 0;
    tc.loop[3] = 0;
    for (int i = 0; i < 4; i++) {
        tc.roi[i] = (int32_t) tc.valid[i];
    }
    tc.spatial[0] = 4 * DIM_K;  // cSpatialPortsNr * dimK
    tc.spatial[1] = DIM_K * DIM_W;
    tc.spatial[2] = tc.spatial[1];
    tc.spatial[3] = tc.spatial[1];
    memcpy(&d[0x0E8 / 4], &tc, sizeof(tc));

    mme_put_sync(d, sob_addr, /*null_desc*/ false);

    // AGU walk bases: 10 input cores (SB0..SB4 x master/slave), then the 4
    // output cores; 20 B each (5 int32 roiBaseOffset)
    const auto agu_in = [](uint32_t sb, uint32_t core) {
        return 0x154u + (sb * 2u + core) * 20u;
    };
    const auto set_agu = [&](uint32_t off, int32_t r0, int32_t r1) {
        d[off / 4 + 0] = (uint32_t) r0;
        d[off / 4 + 1] = (uint32_t) r1;
    };
    set_agu(agu_in(0, 0), 0, 0);                              // SB0 master: A base
    set_agu(agu_in(0, 1), 0, 2 * (int32_t) DIM_C);            // SB0 slave
    set_agu(agu_in(4, 0), 0, 4 * (int32_t) DIM_C);            // SB4 master
    set_agu(agu_in(4, 1), 0, 6 * (int32_t) DIM_C);            // SB4 slave
    set_agu(agu_in(2, 0), 0, 0);                              // SB2 master
    set_agu(agu_in(3, 0), (int32_t) (DIM_K / 4), 0);          // SB3 master
    set_agu(agu_in(2, 1), (int32_t) (2 * DIM_K / 4), 0);      // SB2 slave
    set_agu(agu_in(3, 1), (int32_t) (3 * DIM_K / 4), 0);      // SB3 slave

    d[0x21C / 4] = DIM_W / 8 - 1;  // spatialSizeMinus1A (aPortsNr 8)
    d[0x220 / 4] = DIM_C - 1;      // spatialSizeMinus1B

    const auto agu_out = [](uint32_t wb, uint32_t core) {
        return 0x224u + (wb * 2u + core) * 20u;
    };
    set_agu(agu_out(0, 0), 0, 0);
    set_agu(agu_out(1, 0), (int32_t) (DIM_K / 2), 0);
    set_agu(agu_out(0, 1), 0, 2 * (int32_t) DIM_K);
    set_agu(agu_out(1, 1), (int32_t) (DIM_K / 2), 2 * (int32_t) DIM_K);

    d[0x274 / 4] = DIM_W / 4 - 1;  // spatialSizeMinus1Cout (cSpatialPortsNr 4)
    d[0x278 / 4] = 0;              // conv.kernelSizeMinus1
    d[0x27C / 4] = 0x015A0151u;    // associatedDims 0 (1,2,5) / 1 (2,3,5)
    d[0x280 / 4] = 0x00050163u;    // associatedDims 2 (3,4,5) / 3 (5,0,0)
    d[0x284 / 4] = 0x0000016Du;    // outerLoop: dims (5,5,5), sizeMinus1 0
    d[0x288 / 4] = 0;              // numIterationsMinus1
    d[0x294 / 4] = 0x00040404u;    // rateLimiter aguA/B/aguOut = 4
}

int rung_mme_hello_mul() {
    constexpr uint32_t MME_CTRL   = 0xB000u;  // mmDCORE0_MME_CTRL_LO_BASE & 0xFFFF
    constexpr uint32_t MME_CMD    = MME_CTRL + 0x004u;
    constexpr uint32_t MME_DESC   = MME_CTRL + 0x008u;
    constexpr uint32_t CMD_NORMAL = 0x3FFu;    // aguIn|eu|ap|aguOut|copyAndInc
    constexpr uint32_t CMD_NULL   = 0x83FFu;   // + nullDesc (bit 15)
    constexpr uint32_t FIRE_MAGIC = 0x4D4D4531u;  // "MME1"
    // h52 one-variable probe: libSynapseMme.so's Gaudi2 MmeHalReader declares
    // getMinSoIdx = 0x28D and getMaxSoIdx = 0x2000, i.e. the sync objects an
    // MME may signal start above the driver's user pool (hlthunk
    // first_available_sync_object = 437 on this card). Hard-coded because the
    // allocator only hands out that low range. 0x400 (1024) is in range, clear
    // of the backend's low-range SOB allocations, and below 2048 so the
    // monitor's 8-bit sid field (sob_id / 8) cannot wrap.
    constexpr uint32_t SOB_ID     = 0x400u;
    constexpr size_t   A_BYTES    = 1u << 20;  // 4x the template's A (512x256 f16)
    constexpr size_t   B_BYTES    = 1u << 20;  // 8x the template's B (256x256 f16)
    constexpr size_t   C_BYTES    = 1u << 19;  // 2x the template's Cout

    printf("[MME MARK] start\n");
    setenv("GAUDI_SUBMIT", "legacy", 1);
    const int fd = g_fd_override != 0 ? g_fd_override : hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, nullptr);
    hlthunk_session s;
    if (fd < 0 || !s.attach(fd)) {
        printf("[MME FAIL] no session (fd %d)\n", fd);
        if (fd >= 0) {
            hlthunk_close(fd);
        }
        return 1;
    }

    // h60 item 1: GAUDI_MME_CHAIN=1 runs the scal init on THIS fd before the
    // arm-2 submit. It requires arm 2 (the ECB list is the stream's only
    // consumer); an explicit other arm is a rejection, not a fallback. The
    // init resource owner (`fwst`) lives for the whole rung so the same
    // teardown runs after the submit, exactly as fw_bringup does after its
    // last step.
    const bool chain = env_flag("GAUDI_MME_CHAIN");
    fw_bringup_state fwst;
    if (chain) {
        const char * av = getenv("GAUDI_MME_ARM");
        if (av != nullptr && av[0] != '\0' && (uint32_t) strtoul(av, nullptr, 0) != 2u) {
            printf("[MME FAIL] GAUDI_MME_CHAIN=1 requires GAUDI_MME_ARM=2 (got %s)\n", av);
            hlthunk_close(fd);
            return 1;
        }
        if (on_stub()) {
            printf("[MME SKIP] (stub: GAUDI_MME_CHAIN needs a card; no ccb consumer)\n");
            hlthunk_close(fd);
            return 0;
        }
        mme_print_fw_state("[MME CHAIN] fw before init", fd);
        printf("[MME CHAIN] scal init on this fd (GAUDI_FW_STEPS default 0x7f; "
               "GAUDI_FW_SCHED_ALL default on so ARC0 carries the stream)\n");
        const fw_bringup_init_result fwres = fw_bringup_init(fd, fwst);
        mme_print_fw_state("[MME CHAIN] fw after init", fd);
        if (fwres.fatal) {
            printf("[MME CHAIN] init stopped at an early step (rc %d); no submit\n", fwres.rc);
            hlthunk_close(fd);
            return 1;
        }
        printf("[MME CHAIN] init steps 0x%x rc %d -> %s\n", fwres.steps, fwres.rc,
               fwres.rc == 0 ? "PASS" : "FAIL (submit still runs: the dispatch is the variable)");
    }

    hlthunk_hw_ip_info hw{};
    if (hlthunk_get_hw_ip_info(fd, &hw) != 0 || hw.sram_base_address == 0) {
        printf("[MME FAIL] hw_ip / no user SRAM\n");
        hlthunk_close(fd);
        return 1;
    }

    const uint32_t qid   = g_qid_override ? g_qid_override : 16u;  // DCORE0_MME_0_0
    const uint32_t dcore = gaudi2_qid_dcore(qid);
    printf("[MME INFO] qid %u dcore %u; MME_CTRL_LO low16 0x%x -> status 0x%x cmd 0x%x "
           "desc 0x%x; descriptor %u B\n",
           qid, dcore, MME_CTRL, MME_CTRL, MME_CMD, MME_DESC, DESC_DW * 4);
    if (dcore > 3) {
        printf("[MME FAIL] qid %u is not an engine queue\n", qid);
        hlthunk_close(fd);
        return 1;
    }

    // The block's device-side address (gaudi2_blocks.h: mmDCORE0_MME_CTRL_LO_BASE
    // = 0x1000007FFC0CB000). A WREG packet carries only the low 16 bits of it,
    // so the upper half comes from the issuing QMAN's window -- which is why the
    // same 0xB000 offset from a TPC queue reaches that queue's own block. A
    // MSG_LONG carries all 64 bits, so it reaches this block from any queue.
    // Per-dcore regions are 0x200000 apart (gaudi2_blocks.h MME_QM_ARC_DCCM).
    const uint64_t MME_BASE = 0x1000007FFC0C0000ull + (uint64_t) dcore * 0x200000ull +
                              (uint64_t) MME_CTRL;

    // h292: the descriptor builders moved to file scope (mme_build_*), so
    // the raw-dispatch rung builds the same bytes; the call sites below are
    // the same functions they always were.
    auto build_null_desc = mme_build_null_desc;
    auto build_mul_desc  = mme_build_mul_desc;
    const uint32_t dtype = [&]() {
        const char * v = getenv("GAUDI_MME_DT");
        return (v != nullptr && v[0] != '\0') ? (uint32_t) strtoul(v, nullptr, 0) : 8u;
    }();
    printf("[MME INFO] data type in/out 0x%02x (%s)\n", dtype,
           dtype == 9u ? "bf16" : (dtype == 8u ? "fp16" : "other"));

    // h56 / M8 arm selection: one variable per run. Arm 0 is step 2 exactly
    // as built; arm 1 is step 2's descriptor + command CB with the fence-0
    // increment immediate appended; arm 2 is the same CB submitted as a
    // scheduler ECB list through the scal CCB stream (dispatch layer only).
    // The descriptor, monitor, wait budgets and teardown are shared, so a
    // difference between arms is the CB composition or the dispatch layer.
    // GAUDI_MME_CHAIN=1 forces arm 2 (checked above: an explicit other value
    // is rejected); unset behaves exactly as before.
    const uint32_t arm = chain ? 2u : [&]() {
        const char * v = getenv("GAUDI_MME_ARM");
        return (v != nullptr && v[0] != '\0') ? (uint32_t) strtoul(v, nullptr, 0) : 0u;
    }();
    if (arm > 3u) {
        printf("[MME FAIL] GAUDI_MME_ARM=%u unknown (0 = step 2, 1 = M8 arm 1, "
               "2 = M8 arm 2, 3 = full-address msg_long writes)\n", arm);
        hlthunk_close(fd);
        return 1;
    }
    if (arm == 3u) {
        printf("[MME INFO] arm 3 (MME probe: the same descriptor + command as full-address "
               "msg_long writes at 0x%llx -- the message path carries 64 bits, so a "
               "QMAN whose 16-bit WREG window points at another block can still reach "
               "the MME)\n", (unsigned long long) MME_BASE);
    } else if (arm == 2u) {
        printf("[MME INFO] arm 2 (M8 arm2: the same desc+cmd CB as a scheduler ECB list "
               "through the scal CCB stream)\n");
    } else if (arm == 1u) {
        printf("[MME INFO] arm 1 (M8 arm1: desc LBW + execute cmd + fence-0 increment "
               "immediate)\n");
    } else {
        printf("[MME INFO] arm 0 (h55 baseline: desc LBW + execute cmd, no fence packet)\n");
    }

    // step 1 needs no addresses: a nullDesc command only signals the sync object
    uint32_t d_null[DESC_DW];
    build_null_desc(d_null, (uint32_t) (smsync::sob_addr(dcore, SOB_ID) & 0xFFFFFFFFu));

    cb::builder null_cb;
    null_cb.wreg_bulk(MME_DESC, d_null, DESC_DW, cb::barrier::none);
    null_cb.wreg32(MME_CMD, CMD_NULL, cb::barrier::eng);
    null_cb.align_to(64);

    if (on_stub()) {
        if (arm == 2u) {
            // no stub consumer exists for the scal ccb ring (the stub models
            // its scheduler only when ggml_gaudi_stub_scal_step() is driven,
            // which is the scal_stream rung's job); arm 2 is card-only
            printf("[MME SKIP] (stub: GAUDI_MME_ARM=2 needs a card; no ccb consumer)\n");
            hlthunk_close(fd);
            return 0;
        }
        // the stub journals packets but models no MME engine
        hlthunk_session::cb_buffer scb;
        bool                       ok = s.alloc_cb(scb, null_cb.bytes().size());
        if (ok) {
            memcpy(scb.host, null_cb.bytes().data(), null_cb.bytes().size());
            s.submit(scb, (uint32_t) null_cb.bytes().size(), qid);
            s.free_cb(scb);
            const journal_api j = journal();
            const uint64_t    n = (j.count != nullptr) ? j.count() : 0;
            const auto *      e = (j.get != nullptr && n > 0) ? j.get(n - 1) : nullptr;
            ok = e != nullptr && count_op(e, PACKET_WREG_BULK) >= 1 &&
                 count_op(e, PACKET_WREG_32) >= 1;
        }
        printf("[MME %s] (stub: structure only, CB %zu B, desc @0x%x cmd @0x%x)\n",
               ok ? "PASS" : "FAIL", null_cb.bytes().size(), MME_DESC, MME_CMD);
        hlthunk_close(fd);
        return ok ? 0 : 1;
    }

    // ---- the SM environment: one SOB + one monitor on qid's dcore ------------
    smsync::sm_ids & ids_pool = smsync::sm_ids::instance();
    if (!ids_pool.ensure(fd, dcore, &s.hw_ip())) {
        printf("[MME FAIL] sm id pools dcore %u\n", dcore);
        hlthunk_close(fd);
        return 1;
    }
    const smsync::sm_id_range ids    = ids_pool.acquire(dcore, 1);
    const uint32_t            sob_id = SOB_ID;  // h52: MME-range index, not ids.sob
    const uint32_t            mon_id = ids.mon;
    const uint32_t            sob32  = (uint32_t) (smsync::sob_addr(dcore, sob_id) & 0xFFFFFFFFu);
    printf("[MME INFO] sob %u (0x%08x) mon %u\n", sob_id, sob32, mon_id);

    hlthunk_session::cb_buffer pay_cb;
    if (!s.alloc_cb(pay_cb, 64)) {
        printf("[MME FAIL] monitor payload alloc\n");
        hlthunk_close(fd);
        return 1;
    }
    volatile uint32_t * pay_word = (volatile uint32_t *) pay_cb.host;
    *pay_word = 0;

    // ---- operands: A = 3.0, B = 2.0, Cout = sentinel -------------------------
    struct dev_buf {
        uint64_t handle = 0;
        uint64_t va     = 0;
        size_t   bytes  = 0;
    };
    dev_buf A, B, C;
    void *  a_host   = nullptr;
    void *  b_host   = nullptr;
    void *  c_host   = nullptr;
    void *  cb_stage = nullptr;
    bool    wedged   = false;

    auto alloc_dev = [&](dev_buf & b, size_t bytes) -> bool {
        b.handle = hlthunk_device_memory_alloc(fd, bytes, 0, true, false);
        b.va     = b.handle != 0 ? hlthunk_device_memory_map(fd, b.handle, 0) : 0;
        b.bytes  = bytes;
        return b.va != 0;
    };
    auto cleanup = [&]() {
        if (wedged) {
            // do not unmap anything under a live engine (the h12 page-fault
            // signature): leak, process exit reclaims
            printf("[MME WARN] wedged: leaving buffers mapped, no reset can be avoided\n");
            return;
        }
        for (dev_buf * d : { &A, &B, &C }) {
            if (d->va != 0) {
                hlthunk_memory_unmap(fd, d->va);
                d->va = 0;
            }
            if (d->handle != 0) {
                hlthunk_device_memory_free(fd, d->handle);
                d->handle = 0;
            }
        }
        free(a_host);
        free(b_host);
        free(c_host);
        free(cb_stage);
        if (pay_cb.host != nullptr) {
            s.free_cb(pay_cb);
            pay_cb.host = nullptr;
        }
        hlthunk_close(fd);
    };

    if (posix_memalign(&a_host, 4096, A_BYTES) != 0 ||
        posix_memalign(&b_host, 4096, B_BYTES) != 0 ||
        posix_memalign(&c_host, 4096, C_BYTES) != 0 ||
        posix_memalign(&cb_stage, 4096, 8192) != 0 || a_host == nullptr || b_host == nullptr ||
        c_host == nullptr || cb_stage == nullptr) {
        printf("[MME FAIL] host staging alloc\n");
        cleanup();
        return 1;
    }
    const uint16_t a_half = ggml_fp32_to_fp16(3.0f);
    const uint16_t b_half = ggml_fp32_to_fp16(2.0f);
    const uint16_t c_sent = ggml_fp32_to_fp16(-1.0f);
    for (size_t i = 0; i < A_BYTES / 2; i++) {
        ((uint16_t *) a_host)[i] = a_half;
    }
    for (size_t i = 0; i < B_BYTES / 2; i++) {
        ((uint16_t *) b_host)[i] = b_half;
    }
    for (size_t i = 0; i < C_BYTES / 2; i++) {
        ((uint16_t *) c_host)[i] = c_sent;
    }

    if (!alloc_dev(A, A_BYTES) || !alloc_dev(B, B_BYTES) || !alloc_dev(C, C_BYTES)) {
        printf("[MME FAIL] device malloc A/B/C\n");
        cleanup();
        return 1;
    }
    printf("[MME INFO] A 0x%llx B 0x%llx C 0x%llx (%zu/%zu/%zu bytes)\n",
           (unsigned long long) A.va, (unsigned long long) B.va, (unsigned long long) C.va, A.bytes,
           B.bytes, C.bytes);
    if (!s.copy_h2d_direct(A.va, a_host, A_BYTES) || !s.copy_h2d_direct(B.va, b_host, B_BYTES) ||
        !s.copy_h2d_direct(C.va, c_host, C_BYTES)) {
        printf("[MME FAIL] operand upload\n");
        cleanup();
        return 1;
    }
    printf("[MME INFO] operands staged (A all %u, B all %u, C sentinel %u)\n", a_half, b_half, c_sent);

    // ---- monitor arm / step runner ------------------------------------------
    auto submit_wait = [&](cb::builder & b, uint32_t on_qid, const char * tag, uint64_t to_us,
                           uint32_t * status) -> bool {
        hlthunk_session::cb_buffer cb;
        if (!s.alloc_cb(cb, b.bytes().size())) {
            printf("[MME FAIL] %s alloc\n", tag);
            return false;
        }
        memcpy(cb.host, b.bytes().data(), b.bytes().size());
        const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), on_qid);
        const bool     ok  = seq != 0 && s.wait(seq, to_us, status);
        s.free_cb(cb);
        return ok;
    };

    auto arm_monitor = [&](const char * tag) -> bool {
        *pay_word = 0;
        cb::builder b;
        b.msg_long(smsync::sob_addr(dcore, sob_id), sm_objs::SOB_LONG_RESET, cb::barrier::none);
        b.msg_long(smsync::sob_addr(dcore, sob_id), 0, cb::barrier::none);
        smsync::monitor_desc md{};
        md.dcore        = dcore;
        md.mon_id       = mon_id;
        md.config       = sm_objs::mon_config_word(/*long_sob*/ false, /*cq_en*/ false,
                                                   /*wr_num_minus_1*/ 0, /*lbw_en*/ false);
        md.payload_addr = pay_cb.device_va;
        md.payload_data = FIRE_MAGIC;
        smsync::emit_monitor(b, md);
        b.msg_long(smsync::mon_addr(dcore, mon_id, smsync::mon_reg::arm),
                   sm_objs::mon_arm_for_sob(sob_id, 1, /*equal*/ false), cb::barrier::none);
        b.align_to(64);
        const bool ok = submit_wait(b, s.launch_qid(), tag, 2ull * 1000 * 1000, nullptr);
        printf("[MME] %s arm+reset on qid %u -> %s\n", tag, s.launch_qid(),
               ok ? "posted" : "TIMEOUT");
        return ok;
    };

    auto poll_word = [](volatile uint32_t * w, uint32_t want, uint64_t timeout_us) -> uint64_t {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (*w == want) {
                return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - t0)
                    .count();
            }
            if ((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count() >= timeout_us) {
                return ~0ull;
            }
            usleep(50);
        }
    };

    const uint64_t sram_va = hw.sram_base_address + 0x10000;  // scratch past the base

    // ---- h56 / M8 arm 2: the scal CCB stream submit (local copy) -------------
    // Local copy of gaudi-scal-stream.cpp:gaudi_dispatch_ecb()'s stream branch:
    // the same ECB pair, the same 28-byte ring program, the same PI doorbell.
    // Two deltas, both required here: (a) the engine ARC cpu/group is derived
    // from the queue instead of being pinned to TPC (qid 16 -> ARC31 ->
    // SCHED_GROUP_MME_COMPUTE = 0), (b) the FW state and every program dword
    // are printed so the card log is checkable against the predicted bytes.
    // The copy lives here because gaudi-scal-stream.cpp is outside this
    // probe's edit scope; production dispatch is untouched.
    //
    // Static-desc opcode: gaudi-ecb-list.cpp emits ECB_CMD_STATIC_DESC_V2 = 4,
    // the vendored firmware header's value (gaudi2_arc_eng_packets.h,
    // eng_pkts.cpp) and our golden unit test's. The shipped libscal.so's
    // EngStaticDescPkt instead writes cmd_type 5
    // (synapse-launch/disasm/engStaticDescPkt_build.txt:15: `or $0x5,%esi`).
    // We emit the header's 4 — the FW this arm points at implements the
    // header — and this is deliberately NOT a runtime switch: the arm must
    // carry the list format we intend.
    //
    // Do not call ss->activate_fw() here: it only writes SCAL_INIT_COMPLETED
    // into the sched canary and is valid only once the FW config scratchpads
    // are set up (a full scal-init replay, rung_fw_bringup). Writing it on a
    // fresh front-end would claim an init that never ran.
    auto submit_ecb_list = [&](uint64_t cb_va, uint32_t cb_size) -> bool {
        const uint32_t cpu   = gaudi2_queue_to_arc_cpu(qid);
        const uint32_t group = gaudi2_arc_cpu_to_eng_group(cpu);
        if (cpu == GAUDI2_ARC_CPU_INVALID || group == ENG_GROUP_INVALID) {
            printf("[MME ARM2] qid %u has no engine ARC group (cpu 0x%x)\n", qid, cpu);
            return false;
        }
        // ENG_GROUP_* (BFM/ARC numbering) and SCHED_GROUP_* (scal numbering)
        // agree for MME (0) and TPC (1) but not for PDMA; this probe targets
        // the MME queue only and must not guess a translated group.
        if (group != ENG_GROUP_MME_COMPUTE && group != ENG_GROUP_TPC_COMPUTE) {
            printf("[MME ARM2] qid %u maps to engine group %u; arm 2 supports MME/TPC only\n",
                   qid, group);
            return false;
        }
        std::string   err;
        scal_stream * ss = scal_stream::acquire(fd, &err);
        if (ss == nullptr) {
            printf("[MME ARM2] scal_stream::acquire: %s\n", err.c_str());
            return false;
        }
        ss->refresh_fw();
        const scal_fw_state & fw = ss->fw();
        printf("[MME ARM2] fw canary=0x%08x hb=%u sched_type=%u assert=0x%x exc=0x%x "
               "init_complete=%d -> %s\n",
               fw.canary, fw.heartbeat, fw.sched_type, fw.assert_code, fw.exception_code,
               fw.init_complete() ? 1 : 0,
               fw.init_complete() ? "init replayed, ring may be served"
                                  : "no scal init in this process, expect no consumption");
        if (!ss->registered() && !ss->register_ring(CCB_DEFAULT_STREAM_ID, &err)) {
            printf("[MME ARM2] register_ring: %s\n", err.c_str());
            return false;
        }
        const uint32_t dyn_core  = ss->ecb_area_core_addr();
        const uint32_t stat_core = dyn_core + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        uint8_t *      area      = ss->ecb_area();
        if (ecb::build_dynamic_ecb_list(area, ss->ecb_area_size()) == 0) {
            printf("[MME ARM2] build_dynamic_ecb_list failed\n");
            return false;
        }
        // STATIC_DESC_V2: push `cb_size` bytes fetched from recipe_base[0] into
        // engine ARC `cpu`'s CQ. The size field is 13 bits; the CB is far under.
        const ecb::static_desc sdesc = { cb_size, RECIPE_IDX_PATCHING, /*addr_offset=*/0, cpu };
        if (ecb::build_static_ecb_list(area + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                       ss->ecb_area_size() - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                       &sdesc, 1) == 0) {
            printf("[MME ARM2] build_static_ecb_list failed\n");
            return false;
        }
        ecb::compute_launch launch = {};
        launch.recipe_base            = cb_va;
        launch.recipe_base_index      = RECIPE_IDX_PATCHING;
        launch.engine_group           = group;
        launch.dynamic_list_core_addr = dyn_core;
        launch.static_list_core_addr  = stat_core;
        launch.static_list_bytes      = ECB_CHUNK_SIZE;
        launch.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;

        uint8_t program[ecb::LAUNCH_PROGRAM_SIZE] = {};
        if (ecb::build_compute_launch(program, sizeof(program), launch) != sizeof(program)) {
            printf("[MME ARM2] build_compute_launch failed\n");
            return false;
        }
        // prediction for the card log (index 0 = RECIPE_IDX_PATCHING, group
        // MME = 0, static and dynamic lists one 128-byte chunk each):
        //   w0 = 0x00000129  UPDATE_RECIPE_BASE_V2: opcode 9, 1 addr, 1 group,
        //                    index 0 (test-gaudi-ecb-list's golden form)
        //   w1 = 0x00000000  engine_group_type[0] = MME (TPC would be 0x1)
        //   w2/w3            recipe base = the CB's device VA (runtime)
        //   w4 = 0x0000C007  DISPATCH_COMPUTE_ECB_LIST_V3: opcode 7, group 0,
        //                    single static + single dynamic chunk
        //   w5 = 0x00000001  static_list_offset = 0x100 >> 8
        //   w6               dynamic_list_core_addr >> 8 (runtime)
        const uint32_t * w = (const uint32_t *) program;
        printf("[MME ARM2] program (%u B):", (uint32_t) sizeof(program));
        for (uint32_t i = 0; i < ecb::LAUNCH_PROGRAM_SIZE / 4; i++) {
            printf(" %08x", w[i]);
        }
        printf("\n[MME ARM2] ECB cb=0x%llx (%u B) dyn core=0x%08x stat core=0x%08x "
               "grp %u cpu %u\n",
               (unsigned long long) cb_va, cb_size, dyn_core, stat_core, group, cpu);
        // The engine-side list chunk is the vendored firmware's STATIC_DESC_V2
        // with cmd_type 4 (the shipped libscal.so build writes 5). Print its
        // first words so the card log carries both the ring program above and
        // the command bytes the engine ARC consumes.
        const uint32_t stat_w0 = ecb_static_desc_word0(cpu, cb_size & 0x1FFF,
                                                       RECIPE_IDX_PATCHING, false);
        printf("[MME ARM2] static list: list_size word 0x%08x, STATIC_DESC_V2 w0 0x%08x "
               "(cmd_type %u), w1 offset 0\n",
               ecb_list_size_word(ECB_CHUNK_SIZE, true, true), stat_w0, stat_w0 & 0xFu);
        if (!ss->submit_packet(program, sizeof(program), &err)) {
            printf("[MME ARM2] submit_packet: %s\n", err.c_str());
            scal_stream::release(fd);
            return false;
        }
        printf("[MME ARM2] PI %u rung on stream %u (no CS on this path)\n", ss->pi(),
               ss->stream_id());
        // Release like rung_scal_stream does. acquire() registers an atexit
        // handler that clears the registry; without this release the registry's
        // static destructor tears the map down first and the handler then frees
        // it again ("double free detected in tcache 2", seen 2026-11-04 on rev
        // e441f121e, after the probe had already printed its verdict).
        scal_stream::release(fd);
        return true;
    };

    auto run_step = [&](const char * tag, const uint32_t * desc, uint32_t cmd, uint64_t poll_us,
                        bool & retired, bool fence_inc, bool ecb, bool abs_msg, bool post_null,
                        uint32_t * cb_status) -> bool {
        cb::builder p;
        if (abs_msg) {
            // MME-probe arm 3: the identical descriptor + command, written with
            // MSG_LONG to the block's device-side address instead of WREG to a
            // 16-bit offset. The message path carries all 64 bits, so the
            // issuing queue's register window is irrelevant -- a TPC QMAN can
            // drive the MME, and its CS then retires normally.
            for (uint32_t i = 0; i < DESC_DW; i++) {
                p.msg_long(MME_BASE + 0x008u + (uint64_t) i * 4u, desc[i], cb::barrier::none);
            }
            p.msg_long(MME_BASE + 0x004u, cmd, cb::barrier::none);
        } else {
            p.wreg_bulk(MME_DESC, desc, DESC_DW, cb::barrier::none);
            // h55 one-variable probe: drop the engine barrier from the MME command.
            // cb::barrier::eng sets the packet ctl word's eng_barrier bit (the
            // "engine idle" indication the TPC path arms via exec_eng_barrier in
            // tpc::build_program, gaudi-tpc-desc.h:295-303). The MME is not a QMAN
            // engine with that idle handshake, so the CS never retires; everything
            // else (descriptor, storeEn1, so0Addr, fence) is the h54 build.
            p.wreg32(MME_CMD, cmd, cb::barrier::none);
        }
        // The `qm_idle` probe (arch_status bit 30) shows the engine finishing its
        // work while the idle line to the QMAN stays low. A nullDesc command is
        // "MME will only send syncObject to signal", i.e. a command that does no
        // work but goes through the same descriptor pipeline; the vendor harness
        // has a `nullDescBeforeTest` knob for exactly this kind of priming. One
        // variable: append it after the real command and see whether the
        // pipeline - and with it qm_idle - is released.
        if (post_null) {
            p.wreg32(MME_CMD, CMD_NULL, cb::barrier::none);
        }
        // The descriptor shadow is memory-mapped and readable (GAUDI_MME_DUMP):
        // after a real command it still holds the descriptor, after nullDesc it
        // is empty. If the idle line tracks slot ownership, clearing the shadow
        // after the work has been issued should release it.
        if (env_flag("GAUDI_MME_POST_DESC_CLR")) {
            static const uint32_t zero_desc[DESC_DW] = {};
            p.wreg_bulk(MME_DESC, zero_desc, DESC_DW, cb::barrier::none);
        }
        // h56 / M8 arm 1: the only packet step 2 does not have. PACKET_WAIT
        // with cycles=0 and inc_val=1 adds 1 to this queue's CP_FENCE0_CNT
        // immediately (no delay, no engine job): the QMAN form of scal's
        // FenceIncImmediatePkt (see the rung's header comment for why scal's
        // 4-byte scheduler-ring command cannot ride a QMAN CB). Barrier bits
        // stay 0, and there is deliberately no PACKET_FENCE: nothing in the
        // stream can wait on an engine job the MME never declares.
        if (fence_inc) {
            p.wait(/*cycles*/ 0, /*inc_val*/ 1, /*fence_id*/ 0, cb::barrier::none);
        }
        p.align_to(64);
        const uint32_t cb_size = (uint32_t) p.bytes().size();
        dump_cb(tag, p.bytes().data(), cb_size);
        memcpy(cb_stage, p.bytes().data(), cb_size);
        if (!s.copy_h2d_direct(sram_va, cb_stage, cb_size)) {
            printf("[MME FAIL] %s CB stage to SRAM 0x%llx\n", tag, (unsigned long long) sram_va);
            return false;
        }
        if (!arm_monitor(tag)) {
            return false;
        }
        usleep(1000);  // let the arm post before the command can fire
        uint32_t st = 0;
        if (ecb) {
            // arm 2: there is no direct CS on the ECB-list path, so a CS status
            // is not measurable. If the scheduler FW consumes the ring, the
            // engine ARC pushes the same CB into the MME QMAN's CQ that the
            // legacy chunk addressed; the descriptor SOB and the output are
            // this arm's witnesses, and the FW state above says whether a
            // consumer exists at all.
            retired = false;
            const bool scan = env_flag("GAUDI_MME_SCAN");
            if (scan) {
                mme_qman_sample(fd, "before submit", dcore);
            }
            if (!submit_ecb_list(sram_va, cb_size)) {
                printf("[MME ARM2] %s ECB dispatch failed at the submission step\n", tag);
                return false;
            }
            printf("[MME ARM2] %s dispatched as an ECB list; CS retirement n/a "
                   "(completion witness = SOB + output)\n", tag);
            if (scan) {
                mme_qman_sample(fd, "after submit", dcore);
                usleep(200000);
                mme_qman_sample(fd, "after 200ms", dcore);
            }
            if (chain) {
                mme_print_fw_state("[MME CHAIN] fw after submit", fd);
            }
        } else {
            const uint64_t seq = s.submit_at(sram_va, cb_size, qid);
            retired            = seq != 0 && s.wait(seq, g_timeout_us, &st);
            printf("[MME] %s CB qid %u cmd 0x%03x seq %llu status %u -> %s\n", tag, qid, cmd,
                   (unsigned long long) seq, st, retired ? "retired" : "TIMEOUT");
        }
        if (cb_status != nullptr) {
            *cb_status = st;
        }
        const uint64_t fire_us = poll_word(pay_word, FIRE_MAGIC, poll_us);
        const bool     fired   = fire_us != ~0ull;
        if (fired) {
            printf("[MME] %s SOB %u FIRED (payload 0x%08x, %llu us)\n", tag, sob_id, *pay_word,
                   (unsigned long long) fire_us);
        } else {
            printf("[MME] %s SOB %u did NOT fire within %llu us (payload 0x%08x)\n", tag, sob_id,
                   (unsigned long long) poll_us, *pay_word);
        }
        // The blocker instrument: MME arch_status (+0x000) carries the per-unit
        // done bits and the QM handshake lines -- qm_idle (bit 30) and qm_rdy
        // (bit 31) -- per specs/gaudi2/asic_reg_structs/mme_ctrl_lo_regs.h.
        // Read it while the CS is stuck: it says what the engine still holds,
        // and whether the QM believes the engine is ready.
        {
            uint32_t st     = 0;
            uint32_t cmd_rd = 0;
            const bool ok_st  = gaudi_cfg_read(fd, MME_BASE + 0x000u, &st);
            const bool ok_cmd = gaudi_cfg_read(fd, MME_BASE + 0x004u, &cmd_rd);
            // The three cheap reads left on the blocker, in one pass:
            //  * qm_stall (+0x400) and early_release_status (+0x4B4) in the MME
            //    control block (offsets from gaudi2::block_mme_ctrl_lo);
            //  * where the QMAN's command processor is parked - CURRENT_INST
            //    per CP - plus its barrier config and debug words, all in the
            //    MME QMAN block (mmDCORE0_MME_QM_*, 0x1000 below CTRL_LO).
            // If the CP is parked inside the WREG to the MME the hang is
            // back-pressure; if it is elsewhere, the write completed and the
            // QMAN is waiting on its own accounting.
            if (!retired) {
                const uint64_t qm = MME_BASE - 0x1000u;  // MME_QM is 0x1000 under MME_CTRL_LO
                uint32_t qm_stall = 0, early_rel = 0, barrier = 0, cpcfg = 0;
                uint32_t inst[5] = {}, dbg[3] = {};
                const bool ok_qs = gaudi_cfg_read(fd, MME_BASE + 0x400u, &qm_stall);
                const bool ok_er = gaudi_cfg_read(fd, MME_BASE + 0x4B4u, &early_rel);
                const bool ok_bc = gaudi_cfg_read(fd, qm + 0x330u, &barrier);
                const bool ok_cf = gaudi_cfg_read(fd, qm + 0x890u, &cpcfg);
                for (uint32_t i = 0; i < 5; i++) {
                    gaudi_cfg_read(fd, qm + 0x37Cu + i * 4u, &inst[i]);
                }
                for (uint32_t i = 0; i < 3; i++) {
                    gaudi_cfg_read(fd, qm + 0x3CCu + i * 4u, &dbg[i]);
                }
                printf("[MME QM] %s qm_stall 0x%08x (ok=%d) early_release 0x%08x barrier_cfg 0x%08x "
                       "cp_cfg 0x%08x | current_inst %u:0x%08x %u:0x%08x %u:0x%08x %u:0x%08x %u:0x%08x "
                       "| dbg 0x%08x 0x%08x 0x%08x\n",
                       tag, qm_stall, ok_qs ? 1 : 0, early_rel, barrier, cpcfg,
                       0u, inst[0], 1u, inst[1], 2u, inst[2], 3u, inst[3], 4u, inst[4],
                       dbg[0], dbg[1], dbg[2]);
                (void) ok_er; (void) ok_bc; (void) ok_cf;
                // gaudi_cfg_read enables the driver's debug mode on every call;
                // leaving it on across a submit changes the next step's CS
                // behaviour (measured: status 0 + every later read fails), so
                // close it once the reads are done.
                hl_debug_args off{};
                off.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
                off.enable = 0;
                hlthunk_debug(fd, &off);
            }
            // h237: 0x12345 is not a privileged sentinel on silicon
            // (support_glbl_priv_fetch is simulator-only; silicon does
            // RREG32(addr - region_base)), so this gate may hide a real
            // arch_status word. Left behaviourally unchanged on purpose: whether
            // to drop or reinterpret it is a separate decision.
            if (ok_st && st != 0x12345u) {
                printf("[MME STATUS] %s arch_status 0x%08x: agu_in 0x%02x eu %u ap %u agu_cout 0x%x "
                       "sb_in_empty 0x%02x | accum_free 0x%x qm_idle %u qm_rdy %u\n",
                       tag, st, (unsigned)(st & 0x1f), (unsigned)((st >> 5) & 1),
                       (unsigned)((st >> 6) & 1), (unsigned)((st >> 7) & 3),
                       (unsigned)((st >> 9) & 0x1f), (unsigned)((st >> 23) & 7),
                       (unsigned)((st >> 30) & 1), (unsigned)((st >> 31) & 1));
            } else {
                printf("[MME STATUS] %s arch_status unreadable (0x12345 may be a real value, or "
                       "ioctl failed; raw 0x%08x ok=%d)\n", tag, st, ok_st ? 1 : 0);
            }
            if (ok_cmd && cmd_rd != 0x12345u) {
                printf("[MME STATUS] %s cmd shadow 0x%08x (we wrote 0x%03x)\n", tag, cmd_rd, cmd);
            }
            // Block dump: the status of a *working* step (nullDesc, qm_idle 1)
            // against a hung one (real command, qm_idle 0) is the cheapest way
            // to find what holds the idle line, since only some control-block
            // fields have named offsets anywhere on disk.
            if (env_flag("GAUDI_MME_DUMP")) {
                for (uint32_t off = 0; off < 0x100u; off += 4u) {
                    uint32_t w = 0;
                    if (!gaudi_cfg_read(fd, MME_BASE + off, &w) || w == 0 || w == 0x12345u) {
                        continue;
                    }
                    printf("[MME DUMP] %s ctrl+0x%03x = 0x%08x\n", tag, off, w);
                }
            }
        }
        return fired;
    };

    // ---- step 1: nullDesc → does a command retire at all? -------------------
    const uint64_t wait1_us = [&]() {
        const char * v = getenv("GAUDI_MME_WAIT1_MS");
        return (v != nullptr && v[0] != '\0') ? strtoull(v, nullptr, 0) * 1000ull : 200ull * 1000ull;
    }();
    const uint64_t wait2_us = [&]() {
        const char * v = getenv("GAUDI_MME_WAIT2_MS");
        return (v != nullptr && v[0] != '\0') ? strtoull(v, nullptr, 0) * 1000ull
                                              : 1000ull * 1000ull;
    }();

    bool s1_retired = false;
    printf("[MME MARK] step1 nullDesc begin\n");
    const bool s1_fired = run_step("step1-null", d_null, CMD_NULL, wait1_us, s1_retired,
                                   /*fence_inc*/ false, /*ecb*/ false, /*abs_msg*/ false,
                                   /*post_null*/ false, nullptr);
    printf("[MME RESULT] step1 nullDesc retired=%d fired=%d\n", s1_retired ? 1 : 0,
           s1_fired ? 1 : 0);
    if (!s1_fired) {
        // the two halves are separate facts: a status-0 CB is the QMAN half
        // (M7), the SOB is the engine half. The null arm's signalMask0 is 0
        // (put_sync's null branch), which selects no loop, so it cannot signal
        // by construction (mme-code-research §11.4) — its SOB is not a usable
        // gate. Step2 is gated below on step1 having retired and on the device
        // still answering a fresh allocation.
        printf("[MME RESULT] step1: CB retired=%d (queue half), descriptor SOB fired=0 "
               "(null arm mask0=0 selects no loop)\n",
               s1_retired ? 1 : 0);
    }

    // probe liveness after step1 without touching mapped buffers: a fresh 4 KB
    // allocation is the same driver path h48 saw fail once the AXI fault had
    // started the reset. If it fails, stop here rather than launch step2 into
    // a resetting device.
    auto device_alive = [&]() -> bool {
        const uint64_t h = hlthunk_device_memory_alloc(fd, 4096, 0, true, false);
        if (h == 0) {
            return false;
        }
        hlthunk_device_memory_free(fd, h);
        return true;
    };

    // ---- step 2: the real descriptor + a normal command --------------------
    int rc = 1;
    const bool alive = device_alive();
    printf("[MME RESULT] device alive after step1: %d\n", alive ? 1 : 0);
    if (s1_retired && alive) {
        uint32_t d_mul[DESC_DW];
        build_mul_desc(d_mul, A.va, B.va, C.va, sob32, dtype);
        bool     s2_retired = false;
        uint32_t s2_status  = 0xFFFF;
        // arm 0 is step 2 verbatim (h55's barrier-less command); arm 1 appends
        // the fence-0 increment immediate — the CB packet composition is the
        // single variable; arm 2 keeps the arm-0 CB bytes and changes only the
        // dispatch layer (ECB list through the scal CCB stream). The descriptor
        // is built by the same call above in every arm.
        const bool  fence_inc = arm == 1u;
        const bool  ecb       = arm == 2u;
        const bool  abs_msg   = arm == 3u;
        // MME probe: MmeCmd.maskIdleIndication (bit 12). The spec says "the idle
        // indication to the QMAN is masked", and the QMAN's CS completion is
        // exactly what never arrives when the MME does real work (h55/h56 and
        // the probe's own controls: nullDesc retires, the multiply does not). One bit
        // against arm 0.
        uint32_t    cmd_mul   = CMD_NORMAL;
        if (env_flag("GAUDI_MME_MASK_IDLE")) {
            cmd_mul |= 0x1000u;
            printf("[MME MASKIDLE] command 0x%03x -> 0x%03x (MmeCmd.maskIdleIndication set)\n",
                   CMD_NORMAL, cmd_mul);
        }
        // Direct command-word override, for one-variable probes of the MmeCmd
        // fields (copyAndInc @9, descSel @10, maskIdleIndication @12).
        if (const char * cv = getenv("GAUDI_MME_CMD"); cv != nullptr && cv[0] != '\0') {
            cmd_mul = (uint32_t) strtoul(cv, nullptr, 0);
            printf("[MME CMD] command word overridden: 0x%03x -> 0x%03x\n", CMD_NORMAL, cmd_mul);
        }
        const char * mul_tag  = fence_inc ? "step2-mul-arm1-pkt"
                                          : (ecb ? "step2-mul-arm2-ecb"
                                                 : (abs_msg ? "step2-mul-arm3-msgabs" : "step2-mul"));
        printf("[MME MARK] step2 multiply begin (A all 3.0 x B all 2.0, expected 1536.0)\n");
        if (abs_msg) {
            printf("[MME ARM3] CB = %u x MSG_LONG(desc dword @0x%llx) + MSG_LONG(exec @0x%llx = "
                   "0x%03x) on qid %u; one variable against arm 0 = the address form "
                   "(MSG_LONG is window-less, WREG is not)\n",
                   DESC_DW, (unsigned long long) (MME_BASE + 0x008u),
                   (unsigned long long) (MME_BASE + 0x004u), CMD_NORMAL, qid);
        }
        if (fence_inc) {
            printf("[MME ARM1] CB = WREG_BULK(desc %u dwords @0x%x) + WREG_32(exec @0x%x = 0x%03x) + "
                   "PACKET_WAIT(cycles=0, inc_val=1, id=0) [fence-0 increment immediate]; "
                   "no PACKET_FENCE, no eng_barrier, no msg_barrier\n",
                   DESC_DW, MME_DESC, MME_CMD, CMD_NORMAL);
        }
        if (ecb) {
            printf("[MME ARM2] CB unchanged from step 2 (WREG_BULK desc %u dwords @0x%x + "
                   "WREG_32 exec @0x%x = 0x%03x, 64-B aligned); one variable = dispatch: "
                   "static ECB list (STATIC_DESC_V2 cmd_type 4) + dynamic list + ring program "
                   "(UPDATE_RECIPE_BASE_V2 + DISPATCH_COMPUTE_ECB_LIST_V3)\n",
                   DESC_DW, MME_DESC, MME_CMD, CMD_NORMAL);
        }
        const bool s2_fired =
            run_step(mul_tag, d_mul, cmd_mul, wait2_us, s2_retired, fence_inc, ecb, abs_msg,
                     env_flag("GAUDI_MME_POST_NULL"), &s2_status);
        printf("[MME RESULT] step2 multiply retired=%d fired=%d%s\n", s2_retired ? 1 : 0,
               s2_fired ? 1 : 0,
               fence_inc ? " (M8 arm1 packet CB)"
                         : (ecb ? " (M8 arm2 ECB list)" : (abs_msg ? " (MME-probe arm3 msg_long)" : "")));
        if (ecb) {
            // No CS exists on this path, so "retired" is not the witness. The
            // question the arm answers is three-part and the log names the
            // step: PI submission (printed above), scheduler consumption (the
            // FW state above; with init_complete=0 nothing consumes the ring),
            // engine execution (the descriptor SOB below plus the output).
            printf("[MME ARM2] steps: PI submission printed above; scheduler consumption => "
                   "fw init_complete above; engine SOB %s (output check below)\n",
                   s2_fired ? "fired" : "not fired");
        }
        if (fence_inc) {
            // The fence counter lives in the MME QMAN's local window and is not
            // host-mapped on this queue, so movement is witnessed by the stream
            // draining past the increment packet (a CB that reaches its fence
            // inc and then retires proves the packet executed).
            printf("[MME ARM1] CB status %u -> %s; fence-0 increment executed iff the stream "
                   "drained past it (CP_FENCE0_CNT has no host readback on qid %u)\n",
                   s2_status, s2_retired ? "drained past the fence inc" : "never drained", qid);
            // SOB value: the descriptor's so0 word is an increment from the
            // post-reset 0, so a monitor that fires at >=1 witnesses the value
            // as exactly 1 (the monitor payload is the fire marker, not a read).
            printf("[MME ARM1] SOB %u value = %u (so0 increment from 0, monitor threshold >=1)\n",
                   sob_id, s2_fired ? 1u : 0u);
        }

        // h56: arms 1 and 2 read the output back even when the CB is still BUSY
        // — the engine computes and stores independently of the CS drain
        // (h52-h55 measured the full output under a BUSY CB), and the arms'
        // whole point is to answer retires / fence / output in one run. Arm 2
        // has no CS at all, so its readback is unconditional.
        if (s2_fired || fence_inc || ecb || abs_msg) {
            if (!s2_fired) {
                printf("[MME ARM%d] SOB did not fire; reading Cout anyway (output check)\n",
                       ecb ? 2 : 1);
            }
            // d2h the whole Cout buffer in <=64 KB LIN_DMA packets
            bool ok = true;
            for (size_t off = 0; off < C_BYTES && ok; off += 0x10000) {
                const size_t n = std::min<size_t>(0x10000, C_BYTES - off);
                ok             = s.copy_d2h_direct((uint8_t *) c_host + off, C.va + off, n);
            }
            if (!ok) {
                printf("[MME FAIL] Cout readback\n");
            } else {
                const uint16_t * c    = (const uint16_t *) c_host;
                const uint16_t   want = (dtype == 9u) ? ggml_fp32_to_bf16(1536.0f).bits
                                                      : ggml_fp32_to_fp16(1536.0f);
                const size_t     c_n = C_BYTES / 2;
                size_t           n_want = 0, n_sent = 0, n_other = 0;
                double           se = 0.0, ref2 = 0.0;
                const double     ref = 1536.0;
                for (size_t i = 0; i < c_n; i++) {
                    if (c[i] == want) {
                        n_want++;
                    } else if (c[i] == c_sent) {
                        n_sent++;
                    } else {
                        n_other++;
                    }
                    const double f = (dtype == 9u) ? (double) ggml_bf16_to_fp32(ggml_bf16_t{ c[i] })
                                                   : (double) ggml_fp16_to_fp32((ggml_fp16_t) c[i]);
                    se += (f - ref) * (f - ref);
                    ref2 += ref * ref;
                }
                // hand reference: C[w][k] = sum of 256 products of 3*2 = 1536.0
                printf("[MME] hand ref C[w][k] = 1536.0 for w,k < 4 (256 MACs of 3*2):\n");
                for (uint32_t w = 0; w < 4; w++) {
                    printf("[MME]   w%u:", w);
                    for (uint32_t k = 0; k < 4; k++) {
                        const size_t idx = (size_t) w * DIM_K + k;
                        const float  f   = (dtype == 9u)
                                             ? ggml_bf16_to_fp32(ggml_bf16_t{ c[idx] })
                                             : ggml_fp16_to_fp32((ggml_fp16_t) c[idx]);
                        printf(" %.1f(0x%04x)", f, c[idx]);
                    }
                    printf("\n");
                }
                printf("[MME RESULT] Cout %zu elems: %u=1536.0 x%zu, sentinel x%zu, other x%zu\n", c_n,
                       want, n_want, n_sent, n_other);
                // NMSE against the hand reference (all 131 072 elements):
                // a partial store shows up as ~0.5, a wrong value as ~1.0.
                printf("[MME RESULT] Cout NMSE %.6e (ref^2 %.6e)\n",
                       ref2 > 0.0 ? se / ref2 : -1.0, ref2);
                const bool match = n_want == (size_t) DIM_W * DIM_K && n_other == 0;
                printf("[MME %s] multiply output %s hand reference %u x %zu\n",
                       match ? "PASS" : "FAIL", match ? "matches" : "differs from", want,
                       (size_t) DIM_W * DIM_K);
                if (fence_inc) {
                    // arm 1's falsifier is retirement with the SOB at the
                    // expected value, so a BUSY CB is a FAIL even when the
                    // engine's output is correct.
                    printf("[MME ARM1] verdict: retire=%d so0>=1=%d output=%d\n",
                           s2_retired ? 1 : 0, s2_fired ? 1 : 0, match ? 1 : 0);
                    rc = (match && s2_retired) ? 0 : 1;
                } else if (ecb) {
                    // arm 2 has no CS status: the positive outcome is the ECB
                    // dispatch being consumed and the engine executing it, i.e.
                    // the descriptor SOB fired and the output matches. The
                    // negative outcome names the step in the lines above
                    // (submission / scheduler consumption / engine SOB).
                    printf("[MME ARM2] verdict: dispatch=ecb-list so0>=1=%d output=%d "
                           "(no CS on this path; scheduler consumption = fw init_complete)\n",
                           s2_fired ? 1 : 0, match ? 1 : 0);
                    rc = (match && s2_fired) ? 0 : 1;
                } else {
                    rc = match ? 0 : 1;
                }
            }
        }
    }

    // ---- teardown: disarm the monitor and zero the SOB before unmapping -----
    printf("[MME MARK] teardown begin\n");
    {
        cb::builder c;
        c.msg_long(smsync::mon_addr(dcore, mon_id, smsync::mon_reg::config), 0, cb::barrier::none);
        c.msg_long(smsync::sob_addr(dcore, sob_id), 0, cb::barrier::none);
        c.align_to(64);
        if (!submit_wait(c, s.launch_qid(), "disarm", 2ull * 1000 * 1000, nullptr)) {
            // the SM no longer answers: either the engine wedged or the driver
            // reset the device under us. Unmapping under a live CS is the h12
            // page-fault signature, so leak the buffers and let exit reclaim.
            wedged = true;
        }
        printf("[MME] monitor %u %s, sob %u %s\n", mon_id, wedged ? "NOT disarmed" : "disarmed",
               sob_id, wedged ? "NOT zeroed (device gone, buffers leaked)" : "zeroed");
    }
    if (chain) {
        // The init teardown quiesces the SMs and releases the HBM pool that
        // holds the scheduler FW sections, so it must follow the monitor
        // disarm (which uses the FW-served launch queue) and precede
        // cleanup()'s device unmaps. A wedged device is not touched.
        if (!wedged) {
            mme_print_fw_state("[MME CHAIN] fw before teardown", fd);
            fw_bringup_teardown(fd, fwst);
            printf("[MME CHAIN] init resources released (SM quiesce, counters, HBM pool, debug mode)\n");
        } else {
            printf("[MME CHAIN] wedged: leaving init resources mapped\n");
        }
    }
    *pay_word = 0;
    cleanup();

    printf("[MME MARK] end\n");
    return rc;
}

// ── h292: the raw-dispatch contract (Items 3/4) ────────────────────────────
//
// raw_dispatch is the card-free mock gate. It builds the h289 GEMM CB with the
// tree's own encoder (cb::builder) for the pinned identity operand VAs, and
// carries it through launcher::launch as the h292 raw form on a MUL_MAT-shaped
// descriptor (kernel + three operand views) — the same entry a MUL_MAT uses.
// The mock prints the carrier (group 0, target 5, cb 768 B, static descriptor
// size 768 / addr_offset 0x820, cb md5) and does not compute. The TPC control
// is launched twice, with the seam off and on, and must print the identical
// [gaudi-desc] dump both times.
int rung_raw_dispatch() {
    // h289_cb_identity.cpp's fixed operand VAs + dcore0 SOB 0x400: the CB they
    // produce is the identity pinned at 6e550409f220be04582c20502a57a6ba.
    const uint64_t a_va  = 0x1001600152040000ull;
    const uint64_t b_va  = 0x1001600152060000ull;
    const uint64_t c_va  = 0x1001600152080000ull;
    const uint32_t sob32 = 0xFC101000u;

    uint32_t desc[DESC_DW];
    mme_build_mul_desc(desc, a_va, b_va, c_va, sob32, /*dtype*/ 8u);
    cb::builder cbb;
    cbb.wreg_bulk(0xB008u, desc, DESC_DW, cb::barrier::none);
    cbb.wreg32(0xB004u, 0x3FFu, cb::barrier::none);
    cbb.align_to(64);
    printf("[H292] cb bytes=%zu (expect 768) first=%08x last=%08x\n", cbb.bytes().size(),
           ((const uint32_t *) cbb.bytes().data())[0], ((const uint32_t *) cbb.bytes().data())[191]);

    // the seam default is OFF; the mock gate turns it on explicitly
    unsetenv("GGML_GAUDI_RAW_DISPATCH");
    setenv("GGML_GAUDI_DUMP_DESC", "1", 1);
    setenv("GGML_GAUDI_STUB_COMPUTE", "0", 1);  // record/dump only, never CPU-compute
    launcher * l = create_launcher(launch_mode::MOCK, -1);
    if (l == nullptr) {
        printf("[H292 FAIL] mock launcher\n");
        return 1;
    }

    launch_space space = {};
    const dims_vec a_dims = { { DIM_C, DIM_K, 0, 0, 0 } };
    const dims_vec b_dims = { { DIM_C, DIM_W, 0, 0, 0 } };
    const dims_vec c_dims = { { DIM_K, DIM_W, 0, 0, 0 } };

    // TPC control, seam OFF: the shipped path. Its dump is the control.
    gaudi_launch_desc tpc = gaudi_build(*l, "ggml_gemv_f32", space, in(raw_va(a_va, a_dims, 2)),
                                        in(raw_va(b_va, b_dims, 2)), out(raw_va(c_va, c_dims, 2)));
    printf("[H292] TPC control (seam off):\n");
    const int tpc_off = l->launch(tpc);

    // the same control with the seam ON: no raw form is attached, so the dump
    // must be the identical [gaudi-desc] block
    setenv("GGML_GAUDI_RAW_DISPATCH", "1", 1);
    printf("[H292] TPC control (seam on):\n");
    const int tpc_on = l->launch(tpc);

    // the raw form on the same MUL_MAT-shaped descriptor
    gaudi_launch_desc raw = gaudi_build(*l, "ggml_gemv_f32", space, in(raw_va(a_va, a_dims, 2)),
                                        in(raw_va(b_va, b_dims, 2)), out(raw_va(c_va, c_dims, 2)));
    raw.raw.present            = 1;
    raw.raw.cb_bytes           = 768;
    raw.raw.cb_dev_va          = (uint64_t) (uintptr_t) cbb.bytes().data();
    raw.raw.engine_group       = SCHED_GROUP_MME_COMPUTE;
    raw.raw.qid                = GAUDI2_QID_DCORE0_MME_0_0;
    raw.raw.target_value       = 5;
    raw.raw.cmpt_group_index   = 0;
    raw.raw.recipe_base_index  = RECIPE_IDX_PATCHING;
    raw.raw.recipe_base_offset = 0x820;
    raw.raw.cpu_index          = 0xFE;  // CPU_INDEX_ALL (h289's carrier value)
    printf("[H292] raw dispatch (seam on):\n");
    const int raw_rc = l->launch(raw);

    // h586: the two-chunk carrier's dump. The same 768-B CB published twice —
    // chunk 0 tagged cpu_index 0 at +0x820, chunk 1 tagged 1 at +0xC20. The
    // mock's md5 reader addresses cb_dev_va and cb_dev_va + 0x400, so stage a
    // padded copy instead of reading past cbb's 768-B vector.
    {
        std::vector<uint8_t> pair(0x400 + 768, 0);
        const std::vector<uint8_t> & cb = cbb.bytes();
        memcpy(pair.data(), cb.data(), cb.size());
        memcpy(pair.data() + 0x400, cb.data(), cb.size());
        gaudi_launch_desc raw2 = raw;
        raw2.raw.cb_dev_va                         = (uint64_t) (uintptr_t) pair.data();
        raw2.raw.static_chunks                     = 2;
        raw2.raw.static_ecb_list_eng_offset_chunks = 1;
        raw2.raw.single_static_chunk               = 1;
        setenv("GGML_GAUDI_RAW_DISPATCH", "1", 1);
        printf("[H586] raw dispatch (two-chunk carrier):\n");
        const int raw2_rc = l->launch(raw2);
        printf("[H586 RESULT] two_chunk_rc=%d\n", raw2_rc);
    }

    // the seam-off refusal: the same raw form must not reach the carrier
    unsetenv("GGML_GAUDI_RAW_DISPATCH");
    printf("[H292] raw dispatch (seam off, expect refusal):\n");
    const int raw_off = l->launch(raw);

    delete l;
    printf("[H292 RESULT] tpc_off=%d tpc_on=%d raw_on=%d raw_off=%d\n", tpc_off, tpc_on, raw_rc, raw_off);
    const bool pass = tpc_off == 0 && tpc_on == 0 && raw_rc == 0 && raw_off != 0;
    printf("[H292 %s] mock gate: group 0 / target 5 / cb 768 B / size 768 / offset 0x820 / md5 above\n",
           pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ── h295: scal's own PDMA batch carrier ─────────────────────────────────────
//
// After scal_init the backend's bare LIN_DMA CS (copy_h2d_direct) no longer
// retires: h292 measured the first operand copy leaking a CS and the KMD
// resetting the device on FD close. scal's scheduler FW serves data movement
// through its own command batches, which h289's replay used to publish onto
// the same scal session. The carrier below is lifted from builder
// docker-gaudi/h289_card_mme_replay.c:148-210 — one
// sched_arc_cmd_pdma_batch_transfer_t + one cg-signal packet per submit on
// scal's `compute0` stream, then a completion-group wait. The CB dispatch
// still rides the backend's raw entry (its own stream 31), so the two carriers
// never share a ring. PDMA is the measured carrier for ~0.9 MiB (62.5 GB/s,
// ~15 us; agent-plans/llama.cpp/gaudi/gaudi-dma-exploration.md): EDMA's
// 641 GB/s needs a DRAM-resident CB and a failed arm resets the device.
//
// scal.h is not installed in the image, so the ABI subset is declared here;
// layouts verified against the card host's /tmp/h289probe/scal.h (2026-11-15).
struct h295_pdma_pkt {  // sched_arc_cmd_pdma_batch_transfer_t (36 B)
    uint32_t d0;        // opcode:5 | engine_group:4 | wd:1 | signal_to_cg:1
    uint32_t d1;        // workload:4 | .. | batch_count:3 (bits 18-20) | ..
    uint32_t pay_data;
    uint32_t pay_addr;
    // sched_arc_pdma_commands_params_t batch_params[0] —
    // {uint32 transfer_size; uint64 src_addr; uint64 dst_addr} packed: the
    // SIZE COMES FIRST (gaudi2_arc_sched_packets.h:432-445). h274's simulator
    // copy had src/dst before size; same 36 B total, wrong field offsets, and
    // the first card arm (h295) timed out every cg wait because of it.
    uint32_t transfer_size;
    uint64_t src_addr;
    uint64_t dst_addr;
} __attribute__((packed));
static_assert(sizeof(h295_pdma_pkt) == 36, "PDMA batch packet: 16 B header + 20 B param");
static_assert(offsetof(h295_pdma_pkt, transfer_size) == 16, "batch_params[0].transfer_size");
static_assert(offsetof(h295_pdma_pkt, src_addr) == 20, "batch_params[0].src_addr");
static_assert(offsetof(h295_pdma_pkt, dst_addr) == 28, "batch_params[0].dst_addr");

struct h295_scal_stream_info {  // scal_stream_info_t
    const char * name;
    void *       scheduler_handle;
    unsigned     index;
    unsigned     type;
    unsigned     current_pi;
    void *       control_core_buffer;
    unsigned     submission_alignment;
    unsigned     command_alignment;
    unsigned     priority;
    bool         is_direct_mode;
    uint64_t     fence_counter_address;
};
struct h295_scal_cg_info {  // scal_completion_group_info_t
    void *   scheduler_handle;
    unsigned index_in_scheduler;
    unsigned dcore;
    unsigned sos_base;
    unsigned sos_num;
    unsigned long_so_dcore;
    unsigned long_so_index;
    uint64_t current_value;
    bool     force_order;
    unsigned num_slave_schedulers;
    void *   slave_schedulers[5];  // MAX_SLAVES_PER_CQ
    unsigned index_in_slave_schedulers[5];
};

// h295 Item 0: the four 64-bit operand-address fields of the 768-B CB. The
// descriptor dwords 0..7 are the payload of the first wreg_bulk packet, whose
// header is 8 B, so they occupy CB [0x08,0x28): 0x08 COut1, 0x10 COut0,
// 0x18 baseAddrA, 0x20 baseAddrB. h292's `outside_addr_dwords` counted bytes
// at >= 0x20, a threshold that slices the last field; the measured differing
// offsets for this VA pair are 0x09,0x0a,0x11,0x12,0x19,0x1a,0x21,0x22.
constexpr size_t H295_ADDR_FIELD[4][2] = { { 0x08, 0x10 }, { 0x10, 0x18 }, { 0x18, 0x20 }, { 0x20, 0x28 } };

inline bool h295_in_addr_field(size_t off) {
    for (const auto & f : H295_ADDR_FIELD) {
        if (off >= f[0] && off < f[1]) {
            return true;
        }
    }
    return false;
}

// print every byte offset where `cb` differs from the h289 fixed-VA CB `ref`,
// and report whether they all fall inside the four address fields
static unsigned h295_cb_diff(const uint8_t * cb, const uint8_t * ref, size_t n, bool * inside_only) {
    unsigned nd     = 0;
    bool     inside = true;
    printf("[H295] cb-vs-h289 offsets:");
    for (size_t i = 0; i < n; i++) {
        if (cb[i] == ref[i]) {
            continue;
        }
        nd++;
        const bool in = h295_in_addr_field(i);
        inside        = inside && in;
        printf(" 0x%02zx%s", i, in ? "" : "!(addr-field)");
    }
    printf("  diff_bytes=%u\n", nd);
    *inside_only = inside;
    return nd;
}

// raw_mme — h295 Item 2: one card submit of the h289 GEMM through the backend's
// raw entry point, with the operands and the 768-B CB published by scal's own
// PDMA batch instead of the backend's copy path. The ordering is h289's and it
// is load-bearing: this KMD rounds every hlthunk_device_memory_alloc to a
// 768 MiB page, and scal's global_hbm pool takes all remaining pages at init —
// so (a) a hlthunk device allocation BEFORE scal_init makes scal's pool request
// OOM (measured: scal_init rc=-5, kernel "Cannot allocate device memory (out of
// memory)"), and (b) one AFTER it has no page left. Operands therefore live in
// scal's own hbm_shared pool (scal_allocate_buffer), exactly as h289's replay
// did, and the CB is a carve of that same buffer at recipe_base+0x820. The
// copies ride scal's compute0 stream (PDMA batch + cg-signal + completion
// wait); the launch rides the backend's raw entry (stream 31). Any failure
// before the dispatch aborts with "no submit made".
int rung_raw_mme() {
    constexpr uint32_t QID        = GAUDI2_QID_DCORE0_MME_0_0;  // 16
    constexpr uint32_t SOB_ID     = 0x400u;
    constexpr uint32_t H289_SOB32 = 0xFC101000u;  // smsync::sob_addr(dcore0, 0x400) low 32
    // one scal hbm_shared buffer, carved:
    //   [0x00000 region: CB at +0x820] [0x02000 A] [0x42000 B] [0x62000 C]
    constexpr size_t REGION_BYTES = 0x2000u;
    constexpr size_t A_OFF = 0x02000u, A_BYTES = 0x40000u;  // 512 x 256 f16
    constexpr size_t B_OFF = 0x42000u, B_BYTES = 0x20000u;  // 256 x 256 f16
    constexpr size_t C_OFF = 0x62000u, C_BYTES = 0x80000u;  // 262144 f16 (2x the output)
    constexpr size_t BUF_BYTES = 0xE2000u;
    constexpr size_t CCB_BYTES = 0x10000u;  // scal's compute0 ring (64 KB, scal's floor)

    // h327 Item 1R-c: the captured vendor dynamic ECB list, EMBEDDED verbatim
    // from run_logs/gaudi/device/h267probe/cap/g0_0_dynamic.bin (256 B; the
    // file is not on the card, so it is copied in rather than read at run
    // time). Words: LIST_SIZE{256,topology,yield}, NOP{switch_cq}, SCHED_DMA
    // {dynamic,size 36,off 0}, 0, WD_FENCE_AND_EXEC{dma_completion=1},
    // NOP{pad 58 dwords}, then zero fill.
    static const uint32_t H327_VENDOR_DYNAMIC[64] = {
        0x00010020u, 0x00000101u, 0x00002453u, 0x00000000u,
        0x00000032u, 0x00007401u,
    };
    constexpr uint32_t H327_VENDOR_DYNAMIC_BYTES = sizeof(H327_VENDOR_DYNAMIC);

    if (on_stub()) {
        printf("[H295] card-only rung: the stub cannot answer whether the backend carries the CB\n");
        return 1;
    }

    // ---- 0. the scal runtime (dlopen: scal.h is not installed in the image,
    //         so the ABI is declared here) -----------------------------------
    void * hlog  = dlopen("libhl_logger.so", RTLD_NOW | RTLD_GLOBAL);
    void * hscal = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (hscal == nullptr) {
        printf("[H295 FAIL] libscal.so not loadable (%s) — no submit made\n", dlerror());
        return 1;
    }
    using scal_init_fn       = int (*)(int, const char *, void **, void *);
    using scal_destroy_fn    = int (*)(void *);
    using scal_get_pool_fn   = int (*)(void *, const char *, void **);
    using scal_alloc_fn      = int (*)(void *, uint64_t, void **);
    using scal_info_fn       = int (*)(void *, void *);
    using scal_get_stream_fn = int (*)(void *, const char *, void **);
    using scal_prio_fn       = int (*)(void *, unsigned);
    using scal_setbuf_fn     = int (*)(void *, void *);
    using scal_sinfo_fn      = int (*)(void *, h295_scal_stream_info *);
    using scal_get_cg_fn     = int (*)(void *, const char *, void **);
    using scal_cginfo_fn     = int (*)(void *, h295_scal_cg_info *);
    using scal_submit_fn     = int (*)(void *, unsigned, unsigned);
    using scal_cgwait_fn     = int (*)(void *, uint64_t, uint64_t);

    auto scal_init     = (scal_init_fn) dlsym(hscal, "scal_init");
    auto scal_destroy  = (scal_destroy_fn) dlsym(hscal, "scal_destroy");
    auto get_pool      = (scal_get_pool_fn) dlsym(hscal, "scal_get_pool_handle_by_name");
    auto alloc_buf     = (scal_alloc_fn) dlsym(hscal, "scal_allocate_buffer");
    auto buf_info      = (scal_info_fn) dlsym(hscal, "scal_buffer_get_info");
    auto get_stream    = (scal_get_stream_fn) dlsym(hscal, "scal_get_stream_handle_by_name");
    auto stream_prio   = (scal_prio_fn) dlsym(hscal, "scal_stream_set_priority");
    auto stream_setbuf = (scal_setbuf_fn) dlsym(hscal, "scal_stream_set_commands_buffer");
    auto stream_info   = (scal_sinfo_fn) dlsym(hscal, "scal_stream_get_info");
    auto get_cg        = (scal_get_cg_fn) dlsym(hscal, "scal_get_completion_group_handle_by_name");
    auto cg_info       = (scal_cginfo_fn) dlsym(hscal, "scal_completion_group_get_info");
    auto stream_submit = (scal_submit_fn) dlsym(hscal, "scal_stream_submit");
    auto cg_wait       = (scal_cgwait_fn) dlsym(hscal, "scal_completion_group_wait");
    if (scal_init == nullptr || scal_destroy == nullptr || get_pool == nullptr || alloc_buf == nullptr ||
        buf_info == nullptr || get_stream == nullptr || stream_prio == nullptr || stream_setbuf == nullptr ||
        stream_info == nullptr || get_cg == nullptr || cg_info == nullptr || stream_submit == nullptr ||
        cg_wait == nullptr) {
        printf("[H295 FAIL] libscal.so lacks the init/stream/cg symbols — no submit made\n");
        return 1;
    }
    printf("[H295] scal runtime loaded (hl_logger %s)\n", hlog != nullptr ? "ok" : "absent");

    // ---- 1. device + debug mode; NO device allocation ----------------------
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[H295 FAIL] no device — no submit made\n");
        return 1;
    }
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[H295 FAIL] debug mode — no submit made\n");
        hlthunk_close(fd);
        return 1;
    }

    void * sh = nullptr;
    // h289's proven pre-launch teardown: scal_destroy releases the buffers and
    // the compute0 stream in one step
    auto finish = [&](int rc) {
        if (sh != nullptr) {
            scal_destroy(sh);
            sh = nullptr;
        }
        hlthunk_close(fd);
        return rc;
    };

    // ---- 2. the production FW FIRST (h289's order) -------------------------
    const int init_rc = scal_init(fd, ":/default.json", &sh, nullptr);
    printf("[H295] scal_init rc=%d\n", init_rc);
    if (init_rc != 0) {
        printf("[H295 FAIL] scal_init refused — no submit made\n");
        return finish(1);
    }

    // ---- 3. operands + CB from scal's own pools ----------------------------
    struct scal_buffer_info {
        void *   pool;
        uint32_t core_address;
        void *   host_address;
        uint64_t device_address;
    };
    void *            hp = nullptr, * dp = nullptr;
    void *            ccb = nullptr, * stg = nullptr, * buf = nullptr;
    scal_buffer_info  ccb_bi{}, stg_bi{}, data_bi{};
    const bool pools_ok = get_pool(sh, "host_shared", &hp) == 0 && hp != nullptr &&
                          get_pool(sh, "hbm_shared", &dp) == 0 && dp != nullptr;
    const bool alloc_ok = pools_ok && alloc_buf(hp, CCB_BYTES, &ccb) == 0 && ccb != nullptr &&
                          alloc_buf(hp, BUF_BYTES, &stg) == 0 && stg != nullptr &&
                          alloc_buf(dp, BUF_BYTES, &buf) == 0 && buf != nullptr &&
                          buf_info(ccb, &ccb_bi) == 0 && buf_info(stg, &stg_bi) == 0 &&
                          buf_info(buf, &data_bi) == 0 && ccb_bi.host_address != nullptr &&
                          stg_bi.host_address != nullptr && stg_bi.device_address != 0 &&
                          data_bi.device_address != 0;
    if (!alloc_ok) {
        printf("[H295 FAIL] scal pool/buffers (host %p hbm %p ccb %p stg %p buf %p) — no submit made\n", hp,
               dp, ccb, stg, buf);
        return finish(1);
    }
    const uint64_t region_va = data_bi.device_address;
    const uint64_t a_va      = data_bi.device_address + A_OFF;
    const uint64_t b_va      = data_bi.device_address + B_OFF;
    const uint64_t c_va      = data_bi.device_address + C_OFF;
    printf("[H295] scal pool buffer core 0x%x dev 0x%llx: region 0x%llx A 0x%llx B 0x%llx C 0x%llx\n",
           data_bi.core_address, (unsigned long long) data_bi.device_address,
           (unsigned long long) region_va, (unsigned long long) a_va, (unsigned long long) b_va,
           (unsigned long long) c_va);
    printf("[H295] ccb core 0x%x host %p | stage dev 0x%llx host %p\n", ccb_bi.core_address,
           ccb_bi.host_address, (unsigned long long) stg_bi.device_address, stg_bi.host_address);

    // ---- 3b. scal's compute0 stream + completion group ---------------------
    void *                cg  = nullptr;
    void *                st  = nullptr;
    h295_scal_cg_info     cgi{};
    h295_scal_stream_info si{};
    const int cg_rc    = get_cg(sh, "compute_completion_queue0", &cg);
    const int cgi_rc   = (cg_rc == 0 && cg != nullptr) ? cg_info(cg, &cgi) : -1;
    const int st_rc    = get_stream(sh, "compute0", &st);
    const int prio_rc  = (st_rc == 0 && st != nullptr) ? stream_prio(st, 1 /*SCAL_HIGH_PRIORITY_STREAM*/) : -1;
    const int buf_rc   = (st_rc == 0 && st != nullptr) ? stream_setbuf(st, ccb) : -1;
    const int sinfo_rc = (buf_rc == 0) ? stream_info(st, &si) : -1;
    printf("[H295] cg rc=%d idx=%u | stream rc=%d prio=%d setbuf=%d info=%d sub_align=%u cmd_align=%u\n", cg_rc,
           cgi.index_in_scheduler, st_rc, prio_rc, buf_rc, sinfo_rc, si.submission_alignment, si.command_alignment);
    // h301: the deciding field. scal_stream_info_t.index is the FW stream id
    // (scal getInfo assigns info.index = id; the config's `compute` set has
    // base_idx 0, so compute0 is id 0). The backend registers its ring at
    // CCB_DEFAULT_STREAM_ID = 31. current_pi/fence_counter_address are printed
    // for completeness but are NOT live on gaudi2: localPiValue is only ever
    // set to 0 (scal_init.cpp), and fenceCounterAddress is written only by the
    // gaudi3 direct-mode PDMA stream. cgi.current_value IS the live CG counter.
    printf("[H301] si.index=%u current_pi=%u control_core_buffer=%p fence_ctr=0x%llx | "
           "cgi.index_in_scheduler=%u dcore=%u sos_base=%u sos_num=%u long_so=%u/%u current_value=%llu "
           "force_order=%d slaves=%u idx_in_slaves=[%u,%u,%u,%u,%u]\n",
           si.index, si.current_pi, si.control_core_buffer, (unsigned long long) si.fence_counter_address,
           cgi.index_in_scheduler, cgi.dcore, cgi.sos_base, cgi.sos_num, cgi.long_so_dcore, cgi.long_so_index,
           (unsigned long long) cgi.current_value, cgi.force_order ? 1 : 0, cgi.num_slave_schedulers,
           cgi.index_in_slave_schedulers[0], cgi.index_in_slave_schedulers[1], cgi.index_in_slave_schedulers[2],
           cgi.index_in_slave_schedulers[3], cgi.index_in_slave_schedulers[4]);
    if (cg_rc != 0 || cg == nullptr || cgi_rc != 0 || st_rc != 0 || st == nullptr || buf_rc != 0 || sinfo_rc != 0) {
        printf("[H295 FAIL] scal compute0 stream / completion group — no submit made\n");
        return finish(1);
    }
    // the raw contract's cmpt_group_index is 0; a different runtime index means
    // the barrier would publish where the wait does not look
    if (cgi.index_in_scheduler != 0) {
        printf("[H295 FAIL] compute_completion_queue0 is index %u, the raw contract expects 0 — no submit made\n",
               cgi.index_in_scheduler);
        return finish(1);
    }

    // ---- 4. the CB, and the pre-card delta ---------------------------------
    std::vector<uint16_t> a_host(A_BYTES / 2, ggml_fp32_to_fp16(3.0f));
    std::vector<uint16_t> b_host(B_BYTES / 2, ggml_fp32_to_fp16(2.0f));
    std::vector<uint16_t> c_host(C_BYTES / 2, ggml_fp32_to_fp16(-1.0f));  // sentinel

    const uint32_t sob32 = (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(QID), SOB_ID) & 0xFFFFFFFFu);
    if (sob32 != H289_SOB32) {
        printf("[H295 FAIL] SOB low32 0x%08x != h289's 0x%08x — the CB would not be h289's — no submit made\n", sob32,
               H289_SOB32);
        return finish(1);
    }
    uint32_t desc[DESC_DW];
    mme_build_mul_desc(desc, a_va, b_va, c_va, sob32, 8u);
    cb::builder cbb;
    cbb.wreg_bulk(0xB008u, desc, DESC_DW, cb::barrier::none);
    cbb.wreg32(0xB004u, 0x3FFu, cb::barrier::none);
    cbb.align_to(64);
    if (cbb.bytes().size() != 768) {
        printf("[H295 FAIL] CB %zu != 768 — no submit made\n", cbb.bytes().size());
        return finish(1);
    }
    // h289's fixed-VA CB: the encoder identity (pinned md5) and the reference
    // for the offset list
    uint32_t id_desc[DESC_DW];
    mme_build_mul_desc(id_desc, 0x1001600152040000ull, 0x1001600152060000ull, 0x1001600152080000ull, H289_SOB32, 8u);
    cb::builder idcb;
    idcb.wreg_bulk(0xB008u, id_desc, DESC_DW, cb::barrier::none);
    idcb.wreg32(0xB004u, 0x3FFu, cb::barrier::none);
    idcb.align_to(64);
    // the identity CB from the VAs actually used (the same encoder re-run):
    // must be 0 bytes different from the CB this rung publishes
    cb::builder usedcb;
    usedcb.wreg_bulk(0xB008u, desc, DESC_DW, cb::barrier::none);
    usedcb.wreg32(0xB004u, 0x3FFu, cb::barrier::none);
    usedcb.align_to(64);
    const bool identity_zero = usedcb.bytes().size() == cbb.bytes().size() &&
                               memcmp(usedcb.bytes().data(), cbb.bytes().data(), 768) == 0;

    char     md5_card[33], md5_id[33];
    ecb::md5_hex(cbb.bytes().data(), cbb.bytes().size(), md5_card);
    ecb::md5_hex(idcb.bytes().data(), idcb.bytes().size(), md5_id);
    bool           inside_only = false;
    const unsigned diff_bytes  = h295_cb_diff(cbb.bytes().data(), idcb.bytes().data(), 768, &inside_only);
    const bool     enc_ok      = strcmp(md5_id, "6e550409f220be04582c20502a57a6ba") == 0;
    printf("[H295] cb md5=%s (h289 fixed-VA md5=%s %s) identity_vs_used=%s diff_bytes=%u inside_addr_fields=%d\n",
           md5_card, md5_id, enc_ok ? "MATCH" : "MISMATCH", identity_zero ? "0 B" : "NONZERO", diff_bytes,
           inside_only ? 1 : 0);
    if (!enc_ok || !identity_zero || !inside_only) {
        printf("[H295 FAIL] CB is not h289's re-based — no submit made\n");
        return finish(1);
    }

    // ---- 5. publish region/A/B/C through scal's PDMA batch -----------------
    // h324: GAUDI_RAW_PROGRAM=production is an opt-in arm. It changes TWO
    // things inside one submit (see the report): (a) the scheduler ring
    // program's SHAPE (4 recipe addrs, 4 barrier groups, two dispatches), and
    // (b) where the ECB lists live — production's captured dispatch points the
    // engine at lists in DEVICE memory (the scal pool at 0x52000000), not the
    // scheduler's host-shared region 9. Everything else (the ring, the CB, the
    // operands) is unchanged. Unset or any other value = today's exact bytes
    // and addresses.
    const char * raw_program_env    = getenv("GAUDI_RAW_PROGRAM");
    const bool   production_program = raw_program_env != nullptr && strcmp(raw_program_env, "production") == 0;
    // h327 Item 1R: three seams, each defaulting to today's exact bytes.
    //   GAUDI_RAW_ECB_OPCODE=5  static descriptor opcode (low nibble of word0)
    //   GAUDI_RAW_LISTS=pool    both lists into the scal pool region
    //                           (+0x1000/+0x1100) instead of host_shared
    //   GAUDI_RAW_DYN=vendor    the captured 256-B vendor dynamic list
    const char * raw_opcode_env = getenv("GAUDI_RAW_ECB_OPCODE");
    uint32_t     raw_ecb_opcode = ECB_CMD_STATIC_DESC_V2;
    if (raw_opcode_env != nullptr && raw_opcode_env[0] != '\0') {
        raw_ecb_opcode = (uint32_t) (strtoul(raw_opcode_env, nullptr, 0) & 0xFu);
    }
    const char * raw_lists_env = getenv("GAUDI_RAW_LISTS");
    const bool   pool_lists    = raw_lists_env != nullptr && strcmp(raw_lists_env, "pool") == 0;
    const char * raw_dyn_env   = getenv("GAUDI_RAW_DYN");
    const bool   vendor_dyn    = raw_dyn_env != nullptr && strcmp(raw_dyn_env, "vendor") == 0;
    const uint32_t dyn_list_bytes = vendor_dyn ? H327_VENDOR_DYNAMIC_BYTES : ecb::DYNAMIC_LIST_SIZE;
    if (raw_ecb_opcode != ECB_CMD_STATIC_DESC_V2 || pool_lists || vendor_dyn) {
        printf("[H327] seams: ecb_opcode=%u lists=%s dyn=%s (%u B)\n", raw_ecb_opcode,
               pool_lists ? "pool" : "host_shared", vendor_dyn ? "vendor" : "ours", dyn_list_bytes);
    }
    std::vector<uint8_t> region(REGION_BYTES, 0);
    memcpy(region.data() + 0x820, cbb.bytes().data(), 768);  // recipe_base + 0x820
    if (production_program) {
        // The CB occupies +0x820..+0xB1F, so +0x1000.. is free. Build two
        // dynamic/static ECB pairs in the pool and let the SAME region PDMA
        // publish them. Group 0's static list carries the MME CB descriptor;
        // group 1's static list is LIST_SIZE + NOP only (ZERO descriptors). An
        // empty static list pushes no QMAN command into any TPC CQ and names no
        // kernel, so the TPC CP is never handed anything to execute — it cannot
        // fault. The NOP-only dynamic list is likewise inert.
        const ecb::static_desc psd = { 768, RECIPE_IDX_PATCHING, 0x820, 0xFE };
        if (ecb::build_dynamic_ecb_list(region.data() + 0x1000, ecb::DYNAMIC_LIST_SIZE) == 0 ||
            ecb::build_static_ecb_list(region.data() + 0x1100, ECB_CHUNK_SIZE, &psd, 1, raw_ecb_opcode) == 0 ||
            ecb::build_dynamic_ecb_list(region.data() + 0x1200, ecb::DYNAMIC_LIST_SIZE) == 0 ||
            ecb::build_static_ecb_list(region.data() + 0x1300, ECB_CHUNK_SIZE, nullptr, 0) == 0) {
            printf("[H324 FAIL] production ECB list pairs in the scal pool — no submit made\n");
            return finish(1);
        }
        printf("[H324] production lists in pool: g0 dyn=0x%08x stat=0x%08x | g1 dyn=0x%08x stat=0x%08x\n",
               (uint32_t) (region_va + 0x1000), (uint32_t) (region_va + 0x1100),
               (uint32_t) (region_va + 0x1200), (uint32_t) (region_va + 0x1300));
    } else if (pool_lists) {
        // h327 1R-b: the same two lists built into the scal pool region, so the
        // EXISTING region PDMA publishes them (no new copy). 1R-c replaces the
        // dynamic list with the captured 256-B vendor image verbatim.
        const ecb::static_desc psd = { 768, RECIPE_IDX_PATCHING, 0x820, 0xFE };
        bool dyn_ok = false;
        if (vendor_dyn) {
            memcpy(region.data() + 0x1000, H327_VENDOR_DYNAMIC, sizeof(H327_VENDOR_DYNAMIC));
            dyn_ok = true;
        } else {
            dyn_ok = ecb::build_dynamic_ecb_list(region.data() + 0x1000, ecb::DYNAMIC_LIST_SIZE) != 0;
        }
        if (!dyn_ok ||
            ecb::build_static_ecb_list(region.data() + 0x1100, ECB_CHUNK_SIZE, &psd, 1, raw_ecb_opcode) == 0) {
            printf("[H327 FAIL] pool-resident ECB lists — no submit made\n");
            return finish(1);
        }
        printf("[H327] lists in pool: dyn=0x%08x stat=0x%08x opcode=%u dyn_bytes=%u%s\n",
               (uint32_t) (region_va + 0x1000), (uint32_t) (region_va + 0x1100), raw_ecb_opcode, dyn_list_bytes,
               vendor_dyn ? " (vendor)" : "");
    }

    uint8_t *      P        = (uint8_t *) ccb_bi.host_address;
    uint8_t *      stg_host = (uint8_t *) stg_bi.host_address;
    unsigned       off      = 0;
    unsigned       target   = 0;
    unsigned       nr       = 0;
    const unsigned align    = si.command_alignment ? si.command_alignment : 256u;

    auto pdma_chunk = [&](const void * src, uint64_t dst_off, uint32_t len, const char * tag) -> bool {
        memset(stg_host, 0, len);
        memcpy(stg_host, src, len);

        const unsigned psz = (unsigned) sizeof(h295_pdma_pkt);
        auto           place = [&]() {
            if ((off % align) + psz <= align) {
                return;
            }
            const unsigned rem = align - (off % align);
            memset(P + off, 0, rem);
            if (rem >= 4) {
                const uint32_t nop = sched_nop_word((rem - 4) / 4);
                memcpy(P + off, &nop, 4);
            }
            off += rem;
        };

        place();
        h295_pdma_pkt * t = (h295_pdma_pkt *) (P + off);
        memset(t, 0, psz);
        t->d0            = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_TX_DATA << 5);
        t->d1            = 1u << 18;  // batch_count = 1
        t->src_addr      = stg_bi.device_address;
        t->dst_addr      = data_bi.device_address + dst_off;
        t->transfer_size = len;
        off += psz;

        place();
        h295_pdma_pkt * b = (h295_pdma_pkt *) (P + off);
        memset(b, 0, psz);
        b->d0       = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_TX_DATA << 5) | (1u << 10);  // signal_to_cg
        b->d1       = 1u << 18;
        b->pay_addr = cgi.index_in_scheduler;
        off += psz;

        const int rc = stream_submit(st, off, si.submission_alignment);
        target++;
        const int w  = (rc == 0) ? cg_wait(cg, target, 5000000) : -99;
        bool      ok = rc == 0 && w == 0;
        for (unsigned o = 0; o < len && ok; o += 4096u) {
            uint8_t        back[4096];
            const unsigned c = (len - o < 4096u) ? (len - o) : 4096u;
            ok = gaudi_cfg_read_block(fd, data_bi.device_address + dst_off + o, back, c) &&
                 memcmp(back, (const uint8_t *) src + o, c) == 0;
        }
        printf("[H295] pdma %-6s #%u dst=+0x%05llx len=%u submit=%d wait=%d cmp=%s pi=%u\n", tag, nr,
               (unsigned long long) dst_off, len, rc, w, ok ? "MATCH" : "MISMATCH", off);
        nr++;
        return ok;
    };

    const bool copies_ok = pdma_chunk(region.data(), 0, (uint32_t) REGION_BYTES, "region") &&
                           pdma_chunk(a_host.data(), A_OFF, (uint32_t) A_BYTES, "A") &&
                           pdma_chunk(b_host.data(), B_OFF, (uint32_t) B_BYTES, "B") &&
                           pdma_chunk(c_host.data(), C_OFF, (uint32_t) C_BYTES, "C-in");
    // the CB the dispatch reads, verified explicitly
    bool cb_landed = false;
    if (copies_ok) {
        uint8_t back[768] = {};
        cb_landed         = gaudi_cfg_read_block(fd, region_va + 0x820, back, sizeof(back)) &&
                    memcmp(back, cbb.bytes().data(), sizeof(back)) == 0;
        printf("[H295] cb read-back at region+0x820 %s\n", cb_landed ? "MATCH" : "MISMATCH");
    }
    if (!copies_ok || !cb_landed) {
        printf("[H295 FAIL] operand/CB copy did not land — no submit made\n");
        return finish(1);
    }

    // ---- 6. h301: the rung drives the dispatch itself ----------------------
    // The backend's ring/ECB area lives in the driver-placed host map at core
    // 0xa0000000 — ARC region 10 (GP1), which scal programs to the cores-binary
    // HBM base, not the PCIe host window (scal_init_gaudi2.cpp: unused region
    // => extAddr = m_coresBinaryDeviceAddress). Only region 9 (scal's
    // host_shared pool, core 0x90000000) reaches host memory, so h317 carries
    // the 48-byte program (12-B ALLOC_BARRIER_V2) from a 128 KB host_shared
    // area: ring at +0, dynamic ECB list at +0x10000, static at +0x10100.
    // h324's production arm keeps the ring here for the PROGRAM BYTES only and
    // points the dispatches at ECB lists in the scal pool (region_va, above).
    void *           ring = nullptr;
    scal_buffer_info ring_bi{};
    if (alloc_buf(hp, 0x20000, &ring) != 0 || ring == nullptr || buf_info(ring, &ring_bi) != 0 ||
        ring_bi.host_address == nullptr || ring_bi.core_address == 0) {
        printf("[H301 FAIL] host_shared ring allocation — no submit made\n");
        return finish(1);
    }
    const uint32_t ring_core = ring_bi.core_address;
    uint8_t *      rhost     = (uint8_t *) ring_bi.host_address;
    uint32_t dyn_core = 0, stat_core = 0, dyn2_core = 0, stat2_core = 0;
    if (production_program || pool_lists) {
        // The ring keeps ONLY the program bytes; the engine fetches the ECB
        // lists from the pool copies published above (production's placement,
        // h327 1R-b's GAUDI_RAW_LISTS=pool).
        dyn_core   = (uint32_t) (region_va + 0x1000u);
        stat_core  = (uint32_t) (region_va + 0x1100u);
        if (production_program) {
            dyn2_core  = (uint32_t) (region_va + 0x1200u);
            stat2_core = (uint32_t) (region_va + 0x1300u);
        }
        printf("[H301] host_shared ring core=0x%08x host=%p (program bytes only)\n", ring_core,
               ring_bi.host_address);
    } else {
        dyn_core  = ring_core + 0x10000u;
        stat_core = ring_core + 0x10100u;
        printf("[H301] host_shared ring core=0x%08x dyn=0x%08x stat=0x%08x host=%p\n", ring_core, dyn_core,
               stat_core, ring_bi.host_address);

        bool dyn_ok = false;
        if (vendor_dyn) {
            memcpy(rhost + 0x10000, H327_VENDOR_DYNAMIC, sizeof(H327_VENDOR_DYNAMIC));
            dyn_ok = true;
            printf("[H327] dynamic list = captured vendor image (%u B)\n", dyn_list_bytes);
        } else {
            dyn_ok = ecb::build_dynamic_ecb_list(rhost + 0x10000, ecb::DYNAMIC_LIST_SIZE) != 0;
        }
        if (!dyn_ok) {
            printf("[H301 FAIL] dynamic ECB list build\n");
            return finish(1);
        }
        const ecb::static_desc sd = { 768, RECIPE_IDX_PATCHING, 0x820, 0xFE };
        if (ecb::build_static_ecb_list(rhost + 0x10100, ECB_CHUNK_SIZE, &sd, 1, raw_ecb_opcode) == 0) {
            printf("[H301 FAIL] static ECB list build\n");
            return finish(1);
        }
    }

    // the backend's raw-form launch struct, rebuilt on reachable core addresses
    ecb::compute_launch launch = {};
    launch.recipe_base            = region_va;  // cb_dev_va - 0x820
    launch.recipe_base_index      = RECIPE_IDX_PATCHING;
    launch.engine_group           = SCHED_GROUP_MME_COMPUTE;
    launch.dynamic_list_core_addr = dyn_core;
    launch.static_list_core_addr  = stat_core;
    launch.static_list_bytes      = ECB_CHUNK_SIZE;
    launch.dynamic_list_bytes     = dyn_list_bytes;
    launch.barriers.present                        = 1;
    launch.barriers.alloc.comp_group_index         = 0;
    launch.barriers.alloc.target_value             = 5;
    launch.barriers.alloc.rel_so_set               = 1;
    launch.barriers.alloc.allocate_so_set          = 1;
    launch.barriers.alloc.num_engine_group_type    = 1;
    launch.barriers.alloc.engine_group_type[0]     = SCHED_GROUP_MME_COMPUTE;
    launch.barriers.dispatch.num_engine_group_type = 1;
    launch.barriers.dispatch.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;

    if (production_program) {
        // h324: production's barrier/group shape. ALLOC target 36 (production's
        // +0x00 dword0 = 0x41804806), four engine-group types {0,1,2,3} on both
        // barriers, and a SECOND dispatch to the TPC group on the pool-resident
        // pair. The MME CB and the first dispatch are unchanged.
        launch.barriers.alloc.target_value             = 36;
        launch.barriers.alloc.num_engine_group_type    = 4;
        launch.barriers.dispatch.num_engine_group_type = 4;
        for (uint32_t i = 0; i < 4; i++) {
            launch.barriers.alloc.engine_group_type[i]    = (uint8_t) i;
            launch.barriers.dispatch.engine_group_type[i] = (uint8_t) i;
        }
        launch.production.present                = 1;
        launch.production.engine_group           = SCHED_GROUP_TPC_COMPUTE;
        launch.production.dynamic_list_core_addr = dyn2_core;
        launch.production.static_list_core_addr  = stat2_core;
        launch.production.static_list_bytes      = ECB_CHUNK_SIZE;
        launch.production.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;
    }

    uint8_t        program[ecb::LAUNCH_PROGRAM_PRODUCTION_SIZE + 4] = {};
    const uint32_t np = ecb::build_compute_launch(program, sizeof(program), launch);
    // h317: print the whole program so the card log itself shows the 12-B alloc
    // barrier. The 12 B at +16 is the ALLOC_BARRIER_V2; its third dword is the
    // Gaudi3 degrade/discard word, which production's capture carries as 1.
    printf("[H317] program %u bytes:", np);
    for (uint32_t i = 0; i < np; i++) {
        printf(" %02x", program[i]);
    }
    printf("\n");
    {
        // h324: with 4 recipe addrs the alloc barrier starts after 40 B, not 16.
        const uint32_t upd_bytes = production_program ? (SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + 4 * 2) * 4
                                                      : (SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + 2) * 4;
        const uint32_t want_size = production_program ? ecb::LAUNCH_PROGRAM_PRODUCTION_SIZE
                                                      : ecb::LAUNCH_PROGRAM_BARRIER_SIZE;
        uint32_t       w[3]      = {};
        if (np >= upd_bytes + 12) {
            memcpy(w, program + upd_bytes, sizeof(w));
        }
        printf("[H317] alloc barrier at +%u: %08x %08x %08x (third dword=%u)\n", upd_bytes, w[0], w[1], w[2], w[2]);
        if (production_program) {
            // the two dispatches: group 0 keeps today's encoding (gc_nop 0,
            // eng_off 0); group 1 carries use_gc_nop = 1 (word0 0x...c607).
            const uint32_t d0 = upd_bytes + 12;
            const uint32_t d1 = d0 + SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4;
            uint32_t       dw[6] = {};
            if (np >= d1 + 12) {
                memcpy(dw, program + d0, sizeof(dw));
            }
            printf("[H324] production shape: update=40B alloc@+%u target=%u ngrp=%u | "
                   "disp0 g%u w0=%08x stat=%u eng=%u dyn=%08x | disp1 g%u w0=%08x stat=%u eng=%u dyn=%08x\n",
                   upd_bytes, launch.barriers.alloc.target_value, launch.barriers.alloc.num_engine_group_type,
                   launch.engine_group, dw[0], dw[1] & 0xFFFFu, dw[1] >> 16, dw[2] << 8,
                   launch.production.engine_group, dw[3], dw[4] & 0xFFFFu, dw[4] >> 16, dw[5] << 8);
        }
        if (np != want_size || w[2] != 1u) {
            printf("[H317 FAIL] program %u B, alloc dword2 %u (want %u B / 1) — no dispatch made\n", np, w[2],
                   want_size);
            return finish(1);
        }
    }
    if (np == 0 || np > 256) {
        printf("[H301 FAIL] launch program build (%u)\n", np);
        return finish(1);
    }
    // h317's ONE pre-registered second arm: h289's trailing FENCE_INC_IMMEDIATE
    // (opcode 4, fence 0 - the h274/h277/h284/m6 form is a single dword) after
    // the dispatch barrier. Opt-in by env; only spent if the 12-B program fails.
    uint32_t np_submit = np;
    if (getenv("GAUDI_RAW_DISPATCH_FENCE") != nullptr) {
        const uint32_t fence_word = SCHED_CMD_FENCE_INC_IMMEDIATE & 0x1F;
        memcpy(program + np, &fence_word, sizeof(fence_word));
        np_submit = np + (uint32_t) sizeof(fence_word);
        printf("[H317] arm 2: appended trailing FENCE_INC_IMMEDIATE 0x%08x, program %u B\n", fence_word, np_submit);
    }
    memcpy(rhost, program, np_submit);

    const uint64_t qman_base = 0x1000007FFC0C0000ull;  // DCORE0_MME_QM_ARC_DCCM
    struct wit {
        uint32_t     off;
        const char * name;
        uint32_t     before;
        uint32_t     after;
    };
    wit w[] = { { 0xA1B0, "CQ_TSZ" }, { 0xA1C4, "CQ_PTR" },   { 0xA378, "CP_STS4" },
                { 0xA38C, "CINST_L" }, { 0xA3A0, "CINST_H" }, { 0xB000, "MME_CTRL" },
                { 0xB004, "MME_CMD" } };
    for (auto & r : w) {
        gaudi_cfg_read(fd, qman_base + r.off, &r.before);
    }

    // h313: the compute0 arm. scal creates a stream only from the config's
    // stream sets at init (scal_cfg.cpp:260-279), and the compute scheduler's
    // configured ids are 0..14 (configs/gaudi2/default.json:456-511); the
    // backend registers CCB_DEFAULT_STREAM_ID = 31, which no set covers, so
    // the FW never stages it. This arm carries the SAME 44-B program through
    // scal's compute0 ring — the stream whose ACP doorbell the FW services —
    // and leaves stream 31 untouched.
    const char * stream_env   = getenv("GAUDI_RAW_DISPATCH_STREAM");
    const bool   via_compute0 = stream_env != nullptr && strcmp(stream_env, "compute0") == 0;

    std::string   ss_err;
    scal_stream * ss = scal_stream::acquire(fd, &ss_err);
    if (ss == nullptr) {
        printf("[H301 FAIL] scal_stream::acquire: %s\n", ss_err.c_str());
        return finish(1);
    }
    printf("[H313] dispatch transport=%s\n", via_compute0 ? "compute0" : "stream 31");

    // arm 1 (h308): register ONCE with the reachable host_shared ring. The FW
    // adopts the entry it sees at registration; a post-hoc re-write of ccb[31]
    // is not a new registration. h301 registered the class's driver-placed
    // ring first (core 0xa0000000 = region 10, not FW-readable) and only then
    // repointed the entry at this ring — the FW kept the unreachable address.
    const uint32_t c31_base = CCB_DEFAULT_STREAM_ID * CCB_T_DWORDS * 4;
    uint32_t       ctxt31   = 0;
    ss->read_dccm(c31_base + CCB_FIELD_CTXT, &ctxt31, sizeof(ctxt31));

    // h310: the FW's per-stream context block. ccb[31].ctxt is the DCCM byte
    // offset of a ccb_ctxt_t (qman_fw/engines-arc/include/gaudi2_arc_host_packets.h:28):
    //   +0 dccm_offset  the FW's DCCM CCB staging buffer (SCHED_ARC_CCB_STREAM_BUFF_SIZE*2 = 512 B)
    //   +4 dccm_ci      advances when the FW completes processing a scheduler command
    //   +8 dccm_pi      advances when the FW completes the host->DCCM DMA
    // The FW's record stride is 0x38 (h301: id 31 -> 0x5c68, id 1 -> 0x55d8),
    // so dump the whole record; the named fields are its first three dwords.
    // Base 0 is not a valid context (the FW family starts at 0x55a0), so a 0
    // ctxt reads as UNREAD rather than dumping ccb[] as if it were a context.
    constexpr uint32_t CTXT_DWORDS = 0x38 / 4;
    auto ctxt_dump = [&](const char * tag) {
        uint32_t   base            = 0;
        const bool base_ok         = ss->read_dccm(c31_base + CCB_FIELD_CTXT, &base, sizeof(base)) && base != 0;
        uint32_t   blk[CTXT_DWORDS] = {};
        const bool ok              = base_ok && ss->read_dccm(base, blk, sizeof(blk));
        printf("[H310] ctxt %-13s base=0x%08x %s dccm_offset=0x%08x dccm_ci=%u dccm_pi=%u |", tag, base,
               ok ? "read" : "UNREAD", blk[0], blk[1], blk[2]);
        for (uint32_t i = 0; i < CTXT_DWORDS; i++) {
            printf(" %08x", ok ? blk[i] : 0);
        }
        printf("\n");
    };

    // h317: stream 0's OWN context record. The FW's ccb_ctxt_t family starts at
    // 0x55a0 (id 0 -> 0x55a0, id 31 -> 0x5c68, stride 0x38); dccm_pi at +8
    // advances when the FW completes the host->DCCM DMA for a staged command.
    // h313's arm read only ccb[31].ctxt, so whether compute0's ring was staged
    // went unobserved. 14 dwords = the 0x38-byte record.
    constexpr uint32_t S0_CTXT_BASE = 0x55a0u;
    auto stream0_dump = [&](const char * tag) {
        uint32_t   blk[CTXT_DWORDS] = {};
        const bool ok               = ss->read_dccm(S0_CTXT_BASE, blk, sizeof(blk));
        printf("[H317] stream0 %-12s base=0x%08x %s dccm_offset=0x%08x dccm_ci=%u dccm_pi=%u |", tag,
               S0_CTXT_BASE, ok ? "read" : "UNREAD", blk[0], blk[1], blk[2]);
        for (uint32_t i = 0; i < CTXT_DWORDS; i++) {
            printf(" %08x", ok ? blk[i] : 0);
        }
        printf("\n");
        return ok ? blk[2] : 0xFFFFFFFFu;  // dccm_pi
    };

    // h320: the per-submit progress surface, named from the scal source. scal's
    // streamSubmit writes ACP_PI_REG_<id> = ACP + 4*id (core 0x4E8F000;
    // scal_rt_gaudi2.cpp:137, pointer scal_init_gaudi2.cpp:586); the FW advances
    // ACP_CI_REG_<id> = ACP + 0x100 + 4*id (core 0x4E8F100; arc_farm_arc0_acp_eng_regs.h:151)
    // when it consumes. Neither is a ccb[] field, which is why every ccb[0]
    // read in h301/h308/h313/h317 missed the progress signal.
    auto acp_dump = [&](const char * tag) {
        uint32_t   pi  = 0;
        uint32_t   ci  = 0;
        const bool okp = ss->read_acp(0x000u, &pi);   // ACP_PI_REG_0 (compute0)
        const bool okc = ss->read_acp(0x100u, &ci);   // ACP_CI_REG_0 (compute0)
        printf("[H320] acp %-13s PI0=%u(%s) CI0=%u(%s)\n", tag, pi, okp ? "read" : "UNREAD", ci,
               okc ? "read" : "UNREAD");
    };

    // h324: the FW's own fault surface (vendor/scal/gaudi2_stream_pkts.h):
    // assert_code 0x190, exception_code 0x194, checkpoint_index 0x198. A
    // non-zero assert/exception or a moved checkpoint is a NEW FW-visible
    // response to the production-shaped program; all-zero keeps h320's
    // silence. Printed only on the opt-in arm so the default log is unchanged.
    auto fw_dump = [&](const char * tag) {
        if (!production_program) {
            return;
        }
        uint32_t   a = 0, e = 0, c = 0;
        const bool oka = ss->read_dccm(SCHED_REG_ASSERT_CODE, &a, sizeof(a));
        const bool oke = ss->read_dccm(SCHED_REG_EXCEPTION, &e, sizeof(e));
        const bool okc = ss->read_dccm(SCHED_REG_CHECKPOINT_IX, &c, sizeof(c));
        printf("[H324] fw %-13s assert=%u(%s) exception=%u(%s) checkpoint=%u(%s)\n", tag, a,
               oka ? "read" : "UNREAD", e, oke ? "read" : "UNREAD", c, okc ? "read" : "UNREAD");
    };

    int wl = -99;
    const uint32_t s0_pi_before = stream0_dump("pre-submit");
    acp_dump("pre-submit");
    fw_dump("pre-submit");
    if (via_compute0) {
        // The program goes into scal's OWN compute0 ring at the ring's current
        // PI (advanced by the PDMA packet above), then scal_stream_submit()
        // writes the ACP PI register — the form the FW services 4/4 for PDMA.
        const unsigned align_c = si.command_alignment ? si.command_alignment : 256u;
        if ((off % align_c) != 0) {
            const unsigned rem = align_c - (off % align_c);
            memset(P + off, 0, rem);
            off += rem;
        }
        memcpy(P + off, program, np_submit);
        const int rc = stream_submit(st, off + np_submit, si.submission_alignment);
        printf("[H313] compute0 submit rc=%d pi=%u (program %u B at +0x%x of a %u-B ring, align %u/%u)\n", rc,
               off + np_submit, np_submit, off, (unsigned) CCB_BYTES, si.command_alignment, si.submission_alignment);
        if (rc != 0) {
            printf("[H313 FAIL] compute0 submit rejected — no dispatch made\n");
            return finish(1);
        }
        ctxt_dump("compute0-pre-wait");
        acp_dump("post-submit");
        fw_dump("post-submit");
    } else {
        if (!ss->register_ring(CCB_DEFAULT_STREAM_ID, &ss_err, ring_core, 0x10000u)) {
            printf("[H301 FAIL] register_ring(31): %s\n", ss_err.c_str());
            return finish(1);
        }
        ctxt_dump("pre-db1");
        if (!ss->doorbell(np_submit, &ss_err)) {
            printf("[H301 FAIL] doorbell(31): %s\n", ss_err.c_str());
            return finish(1);
        }
        ctxt_dump("post-db1-now");
        printf("[H301] arm1: ring 0x%08x/65536 on stream %u, PI=%u, ctxt preserved 0x%08x\n", ring_core,
               CCB_DEFAULT_STREAM_ID, np_submit, ctxt31);
        fw_dump("post-submit");
    }

    // ---- 6b. h301: both ccb entries, including the ctxt dword --------------
    // ccb[0] is the stream scal programmed (setStreamBuffer writes only
    // addr+size; the ctxt dword is whatever the FW image/scal left there).
    // ccb[31] is the backend's: register_ring writes addr and size; the FW
    // owns the ctxt dword (h308 stopped clobbering it).
    // If ccb[0].ctxt is nonzero while ccb[31].ctxt is 0, the FW's per-stream
    // DCCM staging offset is the third suspect; if both are 0, ctxt is unused
    // and the stream-id/priority path is the only one left.
    {
        scal_stream * rss  = scal_stream::find(fd);
        uint32_t      c0[3]  = { 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu };
        uint32_t      c31[3] = { 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu };
        const bool    ok0  = rss != nullptr && rss->read_dccm(0 * CCB_T_DWORDS * 4, c0, sizeof(c0));
        const bool    ok31 = rss != nullptr &&
                          rss->read_dccm(CCB_DEFAULT_STREAM_ID * CCB_T_DWORDS * 4, c31, sizeof(c31));
        printf("[H301] ccb[0] %s addr=0x%08x size=%u ctxt=0x%08x | ccb[%u] %s addr=0x%08x size=%u ctxt=0x%08x\n",
               ok0 ? "read" : "UNREAD", c0[0], c0[1], c0[2], CCB_DEFAULT_STREAM_ID, ok31 ? "read" : "UNREAD", c31[0],
               c31[1], c31[2]);
    }

    // ---- 7. wait on the completion group the barrier publishes into --------
    const auto     t0 = std::chrono::steady_clock::now();
    wl                = cg_wait(cg, target + 1, 5000000);
    const uint64_t waited_ms =
        (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    printf("[H295] launch completion wait=%d at target %u (group %u) after %llu ms\n", wl, target + 1,
           cgi.index_in_scheduler, (unsigned long long) waited_ms);
    ctxt_dump("post-db1-wait");
    // h317: did the FW stage compute0's ring? dccm_pi advancing is the witness
    // h313's arm missed.
    const uint32_t s0_pi_after = stream0_dump("post-wait");
    acp_dump("post-wait");
    fw_dump("post-wait");
    printf("[H317] stream0 dccm_pi %u -> %u (delta %d)\n", s0_pi_before, s0_pi_after,
           (int) (s0_pi_after - s0_pi_before));

    // arm 2 (h310): re-arm ONLY ccb[31].ccb_addr (the FW-owned ctxt dword and
    // the size stay), keep the ring content identical, and ring a second
    // doorbell with the same PI. A PI-delta FW stages nothing (dccm_pi stays);
    // a doorbell-triggered FW advances dccm_pi by another np bytes. Guarded by
    // wl != 0 (h308: arm 1 always misses) so a successful launch is not re-rung.
    int wl2 = -99;
    if (wl != 0 && !via_compute0) {
        if (!ss->write_dccm32(c31_base + CCB_FIELD_ADDR, ring_core)) {
            printf("[H310 FAIL] re-arm ccb_addr(31)\n");
            return finish(1);
        }
        ctxt_dump("pre-db2");
        if (!ss->doorbell(np_submit, &ss_err)) {
            printf("[H310 FAIL] doorbell(31) #2: %s\n", ss_err.c_str());
            return finish(1);
        }
        printf("[H310] arm2: re-armed ccb_addr only on stream %u (ring 0x%08x/65536, PI=%u)\n",
               CCB_DEFAULT_STREAM_ID, ring_core, np);
        ctxt_dump("post-db2-now");
        wl2 = cg_wait(cg, target + 2, 5000000);
        printf("[H310] arm2 completion wait=%d at target %u (group %u)\n", wl2, target + 2,
               cgi.index_in_scheduler);
        ctxt_dump("post-db2-wait");
    }

    // h301: the completion counter is a live read (getInfo dereferences pCounter).
    // If it did not reach the target, the barrier never published into this group.
    {
        h295_scal_cg_info cgi_after{};
        const int          cgi_after_rc = cg_info(cg, &cgi_after);
        const unsigned     waited_for   = (wl == 0 || wl2 == -99) ? target + 1 : target + 2;
        printf("[H301] cg counter after wait: rc=%d current_value=%llu (waited for %u)\n", cgi_after_rc,
               (unsigned long long) cgi_after.current_value, waited_for);
    }

    // ---- 8. read C back and compare against the CPU reference --------------
    std::vector<uint16_t> c_back(C_BYTES / 2, 0);
    bool                  rb_ok = true;
    for (size_t offb = 0; offb < C_BYTES && rb_ok; offb += 0x4000) {
        rb_ok = gaudi_cfg_read_block(fd, c_va + offb, (uint8_t *) c_back.data() + offb,
                                     (uint32_t) std::min<size_t>(0x4000, C_BYTES - offb));
    }
    for (auto & r : w) {
        gaudi_cfg_read(fd, qman_base + r.off, &r.after);
    }
    unsigned moved = 0;
    for (auto & r : w) {
        const bool m = r.before != r.after;
        moved += m ? 1u : 0u;
        printf("[H295 WIT] %-9s +0x%03X %08x -> %08x%s\n", r.name, r.off, r.before, r.after, m ? " MOVED" : "");
    }

    const uint16_t want     = ggml_fp32_to_fp16(1536.0f);
    const uint16_t sentinel = ggml_fp32_to_fp16(-1.0f);
    size_t         n_want = 0, n_sent = 0, n_other = 0;
    double         max_abs       = 0.0;
    const size_t   gemm_out      = (size_t) DIM_K * DIM_W;  // 131072
    for (size_t i = 0; i < c_back.size(); i++) {
        const float  got  = ggml_fp16_to_fp32((ggml_fp16_t) c_back[i]);
        const float  ref  = i < gemm_out ? 1536.0f : -1.0f;
        const double diff = std::fabs((double) got - (double) ref);
        max_abs           = diff > max_abs ? diff : max_abs;
        if (i < gemm_out) {
            (c_back[i] == want ? n_want : n_other)++;
        } else {
            (c_back[i] == sentinel ? n_sent : n_other)++;
        }
    }
    const bool dispatch_ok = (wl == 0) || (wl2 == 0);
    const bool pass = rb_ok && dispatch_ok && n_want == gemm_out &&
                      n_sent == c_back.size() - gemm_out && n_other == 0;
    printf("[H295 RESULT] c[%zu]: 1536.0 x%zu, sentinel x%zu, other x%zu, max_abs_diff=%.9g "
           "mismatches=%zu rb=%d arm1=%d arm2=%d moved=%u\n",
           c_back.size(), n_want, n_sent, n_other, max_abs, n_other, rb_ok ? 1 : 0, wl, wl2, moved);
    printf("[H295 %s] MME GEMM through the raw entry point (copies via scal PDMA)\n", pass ? "PASS" : "FAIL");
    printf("[H310 %s] arm1(stream %u, host_shared ring)=%d arm2(re-armed addr + 2nd doorbell, "
           "same stream)=%d transport=%s\n",
           dispatch_ok ? "PASS" : "FAIL", CCB_DEFAULT_STREAM_ID, wl, wl2,
           via_compute0 ? "compute0" : "stream31");

    // ---- teardown: backend stream, then scal's session ---------------------
    scal_stream::release(fd);  // drop the ccb ring/DCCM maps before scal teardown
    scal_destroy(sh);  // releases our buffers and the compute0 stream
    sh = nullptr;
    hlthunk_close(fd);
    return pass ? 0 : 1;
}

// ⓝ mme_chain — h572: the TPC->MME two-CS control.
//
// DOES AN MME OP THAT READS ITS B OPERAND SEE THE BYTES A TPC OP WROTE?
// Control (host-ordered): a TPC fill writes the MME's B tile with a known
// value, then the MME GEMM runs with A=3.0 and B from that tile. The MME's
// output C is the readback. A=3.0, B=2.0 over a 256-deep contraction is C=1536
// at every cell (the h289 control); B pre-staged as -1.0 gives C=-768.0, so the
// value tells WHICH buffer the engine read.
//
// This is a CONTROL, not the one-submit chain. The chain (TPC producer +
// MME consumer under an ASO SW_INC -> PACKET_WAIT handshake in one submit) is
// not expressible on today's carrier: `gaudi_raw_dispatch` (gaudi-launch.h:117)
// carries ONE engine group / one static descriptor, and `dispatch_ecb_stream`
// never sets `compute_launch.production` (gaudi-scal-stream.cpp:650) — the
// two-group field the builder supports (gaudi-ecb-list.h:198) is unreachable
// from the backend. The plan's fallback applies; see the record.
//
//   GAUDI_CHAIN_ARM   control (default) | stale
//     control  TPC fill -> MME  (the delta -768 -> 1536 is the visibility proof)
//     stale    MME with B = -1 only (the sentinel measurement in isolation)
//   GAUDI_CHAIN_N  K (contraction/output depth, default 256; multiples of 128)
// ── h597: the MME seam's first real GEMM on the card ────────────────────────
//
// Model-free carrier: the rung owns fp16 A/B and an fp16 C plane and drives the
// backend's own seam (mme_submit_fp16_abt: the generator's `abt` pair, the
// operand binding, the two 768-B QMAN CBs, the two-chunk ssc=1 carrier). No
// model, no framework edit, no new ELF.
//
// Arms (GAUDI_MMEMAT_ARM):
//   map   M=16 N=5120 K=16, A one-hot (A[i][i]=1) and B[j][k] = bit k of j
//         (k<13) plus three single-column markers. The reference C[i][j] is
//         exact in fp16, so every element is checked bit-exactly: full column
//         coverage, identity column map, identity row map (16 distinct rows).
//   num   GAUDI_MMEMAT_M x GAUDI_MMEMAT_N x GAUDI_MMEMAT_K (default 512x5120x5120):
//         random operands, coverage, NMSE against a host GEMM, wall, TFLOPS.
//   eng0  the num shape with GGML_GAUDI_MME_ENG1=0: the control that must
//         cover exactly half (§11.108).
//
// C is prefilled with a quiet NaN (0x7E00), which finite operands never
// produce, so "coverage" is a real count (the h402 §11.109 sentinel lesson).
static float mme_lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return (float) ((s >> 8) & 0xFFFFu) / 32767.5f - 1.0f;
}

int rung_mme_mulmat() {
    if (on_stub()) {
        printf("[MMEMAT] card-only rung: the stub has no scal-ccb transport\n");
        return 1;
    }
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr || !l->real_device()) {
        printf("[MMEMAT FAIL] no real launcher\n");
        return 1;
    }
    const int fd = l->device_fd();
    if (fd < 0) {
        printf("[MMEMAT FAIL] launcher has no device fd\n");
        return 1;
    }
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        printf("[MMEMAT FAIL] operand session\n");
        return 1;
    }

    // h626 arm F: the seam runs no scal init, and this rung has never run one
    // either — so no scheduler firmware is loaded in the process and nothing can
    // stage the CB, whatever stream it names. (The mme_hello_mul guide says so
    // outright: "Without the chain the log must still say 'no scal init in this
    // process, expect no consumption'.") This opt-in runs the H4 fw bring-up on
    // THIS fd first, exactly as GAUDI_MME_CHAIN does for mme_hello_mul, and
    // keeps the resource owner alive through the submit.
    fw_bringup_state fwst;
    if (env_flag("GAUDI_MMEMAT_SCAL")) {
        mme_print_fw_state("[MMEMAT SCAL] fw before init", fd);
        const fw_bringup_init_result fwres = fw_bringup_init(fd, fwst);
        mme_print_fw_state("[MMEMAT SCAL] fw after init", fd);
        printf("[MMEMAT SCAL] init steps 0x%x rc %d -> %s\n", fwres.steps, fwres.rc,
               fwres.rc == 0 ? "PASS" : "FAIL (submit still runs: the dispatch is the variable)");
    } else {
        printf("[MMEMAT] no scal init in this process (GAUDI_MMEMAT_SCAL=1 adds it); "
               "expect no consumption\n");
    }

    const char * arm_env = getenv("GAUDI_MMEMAT_ARM");
    const std::string arm = (arm_env != nullptr && arm_env[0] != '\0') ? arm_env : "num";
    uint32_t M = env_u32("GAUDI_MMEMAT_M", 512);
    uint32_t N = env_u32("GAUDI_MMEMAT_N", 5120);
    uint32_t K = env_u32("GAUDI_MMEMAT_K", 5120);
    const bool map_arm = arm == "map";
    if (map_arm) {
        M = 16;
        N = env_u32("GAUDI_MMEMAT_N", 5120);
        K = 16;
        if (N < 2) {
            N = 5120;
        }
    }

    const size_t a_elems = (size_t) M * K;
    const size_t b_elems = (size_t) N * K;
    const size_t c_elems = (size_t) M * N;
    printf("[MMEMAT] arm=%s M=%u N=%u K=%u (A %zu B %zu C %zu fp16)\n", arm.c_str(), M, N, K, a_elems,
           b_elems, c_elems);

    std::vector<uint16_t> a16(a_elems), b16(b_elems), c16(c_elems, 0x7E00u);
    std::vector<float>    ref(c_elems, 0.0f);
    uint32_t seed = 0x9E3779B9u;

    if (map_arm) {
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t k = 0; k < K; ++k) {
                a16[(size_t) i * K + k] = ggml_fp32_to_fp16(k == i ? 1.0f : 0.0f);
            }
        }
        for (uint32_t j = 0; j < N; ++j) {
            for (uint32_t k = 0; k < K; ++k) {
                float v = 0.0f;
                if (k < 13) {
                    v = ((j >> k) & 1u) != 0 ? 1.0f : 0.0f;
                } else if (k == 13) {
                    v = j == 0 ? 1.0f : 0.0f;
                } else if (k == 14) {
                    v = j == 1 ? 1.0f : 0.0f;
                } else if (k == 15) {
                    v = j == N - 1 ? 1.0f : 0.0f;
                }
                b16[(size_t) j * K + k] = ggml_fp32_to_fp16(v);
            }
        }
        // exact reference: C[i][j] = B[j][i] (A is the identity)
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                ref[(size_t) i * N + j] = ggml_fp16_to_fp32(b16[(size_t) j * K + i]);
            }
        }
    } else {
        for (size_t i = 0; i < a_elems; ++i) {
            a16[i] = ggml_fp32_to_fp16(0.5f * mme_lcg(seed));
        }
        for (size_t i = 0; i < b_elems; ++i) {
            b16[i] = ggml_fp32_to_fp16(0.5f * mme_lcg(seed));
        }
        printf("[MMEMAT] building the host reference GEMM (%zu outputs, K=%u)...\n", c_elems, K);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                const uint16_t * arow = &a16[(size_t) i * K];
                const uint16_t * brow = &b16[(size_t) j * K];
                float            acc  = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += ggml_fp16_to_fp32(arow[k]) * ggml_fp16_to_fp32(brow[k]);
                }
                ref[(size_t) i * N + j] = acc;
            }
        }
    }

    // Distinct scratch SLOTS: scratch() is keyed by size, so B and C at the
    // same element count would alias (measured h597 arm 1: B and C got the same
    // VA) and the engine would write C over the plane it is reading.
    const uint64_t a_va = l->scratch_slot(1, a_elems * 2u);
    const uint64_t b_va = l->scratch_slot(2, b_elems * 2u);
    const uint64_t c_va = l->scratch_slot(4, c_elems * 2u);
    if (a_va == 0 || b_va == 0 || c_va == 0) {
        printf("[MMEMAT FAIL] scratch alloc (A 0x%llx B 0x%llx C 0x%llx)\n", (unsigned long long) a_va,
               (unsigned long long) b_va, (unsigned long long) c_va);
        return 1;
    }
    printf("[MMEMAT] scratch A 0x%llx B 0x%llx C 0x%llx\n", (unsigned long long) a_va,
           (unsigned long long) b_va, (unsigned long long) c_va);
    if (!sess.copy_h2d(a_va, a16.data(), a16.size() * 2u) || !sess.copy_h2d(b_va, b16.data(), b16.size() * 2u) ||
        !sess.copy_h2d(c_va, c16.data(), c16.size() * 2u)) {
        printf("[MMEMAT FAIL] operand upload\n");
        return 1;
    }

    const uint32_t sob32 =
        (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(GAUDI2_QID_DCORE0_MME_0_0), 0x400) & 0xFFFFFFFFull);
    ggml::gaudi::mme::desc_shape    shape = { M, N, K };
    ggml::gaudi::mme::seam_operands ops   = { a_va, b_va, c_va, sob32, true };
    uint64_t                        wall  = 0;
    std::string                     err;
    const bool ok = ggml::gaudi::mme_submit_fp16_abt(*l, shape, ops, &wall, &err);
    const int  rc = ok ? 0 : 1;
    if (!ok) {
        printf("[MMEMAT %s] submit: %s (wall %llu us)\n", arm.c_str(),
               err.empty() ? "(no reason reported)" : err.c_str(), (unsigned long long) wall);
    }

    // h597 attribution: did the CB reach the engine at all? MME_CTRL_LO's
    // status (+0x000) / CMD (+0x004) / descriptor shadow (+0x008). The h505
    // oracle: CMD 0x83ff = executed, 0x3ff = fetched but not executed, 0 =
    // nothing arrived. Three TARGETED reads — the wide QMAN scan is not risked
    // (§11.103.3: a read-only arm there reset the card).
    {
        uint32_t       reg[3] = { 0, 0, 0 };
        const uint64_t base   = 0x1000007FFC0CB000ull;  // MME_CTRL_LO (hcq0)
        for (int i = 0; i < 3; ++i) {
            hl_debug_args mode{};
            mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
            mode.enable = 1;
            hlthunk_debug(fd, &mode);
            hl_debug_params_read_block rb{};
            rb.cfg_address  = base + 4u * (uint64_t) i;
            rb.user_address = (uint64_t) (uintptr_t) &reg[i];
            rb.size         = 4;
            hl_debug_args d{};
            d.op         = GAUDI_HL_DEBUG_OP_READBLOCK;
            d.input_ptr  = (uint64_t) (uintptr_t) &rb;
            d.input_size = sizeof(rb);
            if (hlthunk_debug(fd, &d) != 0) {
                reg[i] = 0xDEADBEEFu;
            }
        }
        printf("[MMEMAT] MME_CTRL status=0x%08x CMD=0x%08x desc0=0x%08x "
               "(h505: executed 0x83ff / fetched-only 0x3ff / nothing 0)\n",
               reg[0], reg[1], reg[2]);
        // h616: the dcore0 QMAN CQ / PQ surface (base 0x1000007FFC0C0000,
        // the offsets mme_qman_sample names). CQ_TSZ/CQ_PTR flat = the CB never
        // landed in the engine's completion queue (the CLOSE branch); PQ_PI >
        // PQ_CI means the CP holds an unconsumed push (staged but not fetched).
        static const struct {
            uint32_t     off;
            const char * name;
        } qregs[] = {
            { 0xA1B0, "CQ_TSZ" }, { 0xA1C4, "CQ_PTR" }, { 0xA080, "PQ_PI" },
            { 0xA090, "PQ_CI" },  { 0xA368, "CP_STS0" },
        };
        const uint64_t qbase = 0x1000007FFC0C0000ull;  // dcore0 MME QMAN DCCM
        printf("[MMEMAT] QMAN:");
        for (const auto & r : qregs) {
            hl_debug_args mode{};
            mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
            mode.enable = 1;
            hlthunk_debug(fd, &mode);
            uint32_t                   v = 0xDEADBEEFu;
            hl_debug_params_read_block rb{};
            rb.cfg_address  = qbase + (uint64_t) r.off;
            rb.user_address = (uint64_t) (uintptr_t) &v;
            rb.size         = 4;
            hl_debug_args d{};
            d.op         = GAUDI_HL_DEBUG_OP_READBLOCK;
            d.input_ptr  = (uint64_t) (uintptr_t) &rb;
            d.input_size = sizeof(rb);
            if (hlthunk_debug(fd, &d) != 0) {
                v = 0xDEADBEEFu;
            }
            printf(" %s=0x%08x", r.name, v);
        }
        printf("\n");
    }

    // read C back regardless: a stalled submit that still wrote C is a distinct
    // finding from one that wrote nothing.
    std::vector<uint16_t> got(c_elems, 0);
    if (!sess.copy_d2h(got.data(), c_va, got.size() * 2u)) {
        printf("[MMEMAT FAIL] C read-back\n");
        return 1;
    }
    size_t sentinel = 0, nan_out = 0, exact = 0, wrong = 0;
    double se = 0.0, ss = 0.0, max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < c_elems; ++i) {
        if (got[i] == 0x7E00u) {
            ++sentinel;
        }
        const float g = ggml_fp16_to_fp32(got[i]);
        const float r = ref[i];
        if (std::isnan(g)) {
            ++nan_out;
        }
        if (got[i] == ggml_fp32_to_fp16(r)) {
            ++exact;
        } else if (!std::isnan(g)) {
            ++wrong;
        }
        const double d = (double) g - (double) r;
        se += d * d;
        ss += (double) r * (double) r;
        max_abs = std::max(max_abs, std::fabs((double) d));
        max_ref = std::max(max_ref, std::fabs((double) r));
    }
    const size_t   covered = c_elems - sentinel;
    const double   nmse    = ss > 0.0 ? se / ss : (se == 0.0 ? 0.0 : -1.0);
    const double   gflop   = 2.0 * (double) M * (double) N * (double) K * 1e-9;
    const double   tflops  = wall > 0 ? gflop / ((double) wall * 1e-6) : 0.0;
    printf("[MMEMAT] C %zu/%zu stored (%.2f%%), NaN %zu, exact %zu, wrong %zu\n", covered, c_elems,
           100.0 * (double) covered / (double) c_elems, nan_out, exact, wrong);
    printf("[MMEMAT] NMSE %.6e max_abs %.6g max_ref %.6g | wall %llu us engine-only, %.1f GFLOP -> %.1f TFLOPS\n",
           nmse, max_abs, max_ref, (unsigned long long) wall, gflop, tflops);

    bool pass = ok;
    if (map_arm) {
        pass = pass && covered == c_elems && wrong == 0 && exact == c_elems;
    } else {
        pass = pass && covered > 0 && (ss == 0.0 || nmse <= 1e-4);
        if (arm == "eng0") {
            printf("[MMEMAT] engine-0 control: expected exactly half (%zu of %zu)\n", c_elems / 2u, c_elems);
            pass = covered * 2u <= c_elems + c_elems / 8u && covered * 2u >= c_elems - c_elems / 8u;
        }
    }
    printf("[MMEMAT %s] arm=%s coverage %zu/%zu wrong %zu nmse %.3e wall %llu us\n", pass ? "PASS" : "FAIL",
           arm.c_str(), covered, c_elems, wrong, nmse, (unsigned long long) wall);
    return rc == 0 && pass ? 0 : 1;
}

// ---------------------------------------------------------------------------
// h627 — mme_scal_carrier: the generator's GEMM on the probe's carrier
// ---------------------------------------------------------------------------
// rung_mme_mulmat's seam half (the vendored `abt` pair, bound operands, two
// 768-B QMAN CBs) carried exactly the way the only MME program that ever
// retired is carried (§11.104.1; docker-gaudi/h402_c_fp16_probe.c):
//
//   * scal's production init on THIS fd (libscal via dlopen) — the seam rung
//     never loads scheduler firmware, so every `MME_CMD 0` in h597/h607/h612/
//     h616/arm-S was taken with no consumer;
//   * operands and the region image live in scal's own pools: this KMD rounds
//     every hlthunk_device_memory_alloc to a 768 MiB page and scal's
//     global_hbm takes the rest at init, so an hlthunk allocation before it
//     OOMs scal and one after it finds no page (h295);
//   * the image + operands are published by scal's PDMA batch transfer on
//     compute0 with signal_to_cg, one completion-group wait per chunk (h295's
//     4/4 carrier);
//   * the launch is the 80-B E1 program (2-base recipe, alloc(rel=0,alloc=1,
//     target 5), DISPATCH_V3 ssc=1/eng_offset=1, dispatch barrier, FENCE_INC,
//     release-only barrier) submitted on scal's compute0 ring;
//   * the four operand bases (desc 0x000/0x008/0x010/0x018) are bound before
//     the CB is built — the generator emits them 0 (§11.120) — and the CB is
//     READ BACK to prove the patch landed before anything is dispatched.
//
// One variable against rung_mme_mulmat: the carrier (and, with it, where the
// bytes live). Generator, operand values and the host reference are the same.
// Card-only; any pre-submit failure says "no submit made".
// h627.3 — the captured vendor WorkDist dynamic chunk, byte-for-byte, and the
// 36-byte context blob it DMAs (from base index 2, offset 0). Both are verbatim
// from run_logs/gaudi/device/h267probe/cap/ (g0_0_dynamic.bin, and
// g0_0_dma0_idx2_off0.bin = 0x3ff, 0x101, zeros). §11.91: "The first command is
// always WorkDist" and our 256-B shell carries none; §11.104.1's proven E1
// recipe says "dynamic = the captured WorkDist list". This arm's ONE variable is
// therefore the dynamic chunk: the shell -> the capture, blob included.
static const uint32_t H627_WORKDIST_DYN[64] = {
    0x00010020u, 0x00000101u, 0x00002453u, 0x00000000u,
    0x00000032u, 0x00007401u,
};
static const uint32_t H627_WORKDIST_CTXT[9] = {  // mme_wd_ctxt_t, 36 B
    0x000003ffu, 0x00000101u, 0, 0, 0, 0, 0, 0, 0,
};

int rung_mme_scal_carrier() {
    using namespace ggml::gaudi;

    constexpr uint64_t QMAN_QM_BASE = 0x1000007FFC0C0000ull;  // dcore0 MME QMAN DCCM
    constexpr uint64_t MME_CTRL_LO  = 0x1000007FFC0CB000ull;  // MME_CTRL status/CMD/desc0
    constexpr uint32_t REGION_BYTES = 0x10000u;               // image: lists + both CBs
    constexpr size_t   STAGE_BYTES  = 8u << 20;               // one PDMA chunk
    constexpr uint32_t CCB_BYTES    = 0x10000u;               // scal's compute0 ring floor
    constexpr size_t   OP_CAP       = 200u << 20;             // 256 MB pool - the rest
    // the probe's image layout inside the region (h402 :566-600)
    constexpr uint32_t RECIPE_OFF = 0x8000u;
    constexpr uint32_t DYN_OFF    = 0x8400u;
    constexpr uint32_t STAT_OFF   = 0x8500u;
    constexpr uint32_t CB0_OFF    = 0x8820u;  // RECIPE_OFF + 0x820
    constexpr uint32_t CB1_OFF    = 0x8C20u;  // + one seam_engine_stride (0x400)

    if (on_stub()) {
        printf("[MCARR] card-only rung: the stub has no scal runtime and no MME\n");
        return 1;
    }

    // ---- 0. the scal runtime (scal.h is not installed; ABI as h295/raw_mme) --
    dlopen("libhl_logger.so", RTLD_NOW | RTLD_GLOBAL);
    void * hscal = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (hscal == nullptr) {
        printf("[MCARR FAIL] libscal.so not loadable (%s) — no submit made\n", dlerror());
        return 1;
    }
    using scal_init_fn       = int (*)(int, const char *, void **, void *);
    using scal_destroy_fn    = int (*)(void *);
    using scal_get_pool_fn   = int (*)(void *, const char *, void **);
    using scal_alloc_fn      = int (*)(void *, uint64_t, void **);
    using scal_info_fn       = int (*)(void *, void *);
    using scal_get_stream_fn = int (*)(void *, const char *, void **);
    using scal_prio_fn       = int (*)(void *, unsigned);
    using scal_setbuf_fn     = int (*)(void *, void *);
    using scal_sinfo_fn      = int (*)(void *, h295_scal_stream_info *);
    using scal_get_cg_fn     = int (*)(void *, const char *, void **);
    using scal_cginfo_fn     = int (*)(void *, h295_scal_cg_info *);
    using scal_submit_fn     = int (*)(void *, unsigned, unsigned);
    using scal_cgwait_fn     = int (*)(void *, uint64_t, uint64_t);
    auto scal_init     = (scal_init_fn) dlsym(hscal, "scal_init");
    auto scal_destroy  = (scal_destroy_fn) dlsym(hscal, "scal_destroy");
    auto get_pool      = (scal_get_pool_fn) dlsym(hscal, "scal_get_pool_handle_by_name");
    auto alloc_buf     = (scal_alloc_fn) dlsym(hscal, "scal_allocate_buffer");
    auto buf_info      = (scal_info_fn) dlsym(hscal, "scal_buffer_get_info");
    auto get_stream    = (scal_get_stream_fn) dlsym(hscal, "scal_get_stream_handle_by_name");
    auto stream_prio   = (scal_prio_fn) dlsym(hscal, "scal_stream_set_priority");
    auto stream_setbuf = (scal_setbuf_fn) dlsym(hscal, "scal_stream_set_commands_buffer");
    auto stream_info   = (scal_sinfo_fn) dlsym(hscal, "scal_stream_get_info");
    auto get_cg        = (scal_get_cg_fn) dlsym(hscal, "scal_get_completion_group_handle_by_name");
    auto cg_info       = (scal_cginfo_fn) dlsym(hscal, "scal_completion_group_get_info");
    auto stream_submit = (scal_submit_fn) dlsym(hscal, "scal_stream_submit");
    auto cg_wait       = (scal_cgwait_fn) dlsym(hscal, "scal_completion_group_wait");
    if (!scal_init || !scal_destroy || !get_pool || !alloc_buf || !buf_info || !get_stream ||
        !stream_prio || !stream_setbuf || !stream_info || !get_cg || !cg_info || !stream_submit || !cg_wait) {
        printf("[MCARR FAIL] libscal.so lacks the init/stream/cg symbols — no submit made\n");
        return 1;
    }

    // ---- 1. device + debug mode; no hlthunk allocation ----------------------
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[MCARR FAIL] no device — no submit made\n");
        return 1;
    }
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[MCARR FAIL] debug mode — no submit made\n");
        hlthunk_close(fd);
        return 1;
    }
    void * sh = nullptr;
    // h648: operands from the backend's hlthunk operand class (GAUDI_H648_OPS).
    // Declared before `finish` so the unmap/free run while the fd is still open.
    uint64_t h648_ops_handle = 0, h648_ops_va = 0;
    auto   finish = [&](int rc) {
        if (sh != nullptr) {
            // h627.25: the fixture that leaves the card clean sleeps ONE SECOND
            // between its verdict and scal_destroy (h495_sob_probe.c:2180-2182).
            // This rung tore down the instant the last completion arrived, and
            // every run reset the device with PCIE_ADDR_DEC_ERR afterwards --
            // through scal_destroy, through GAUDI_MCARR_NODESTROY, and with the
            // pdma_rx stream never registered. GAUDI_MCARR_SETTLE_MS makes that
            // one-second window one variable.
            const uint32_t settle_ms = env_u32("GAUDI_MCARR_SETTLE_MS", 0);
            if (settle_ms != 0) {
                printf("[MCARR] settle %u ms before teardown (the probe's sleep)\n", settle_ms);
                fflush(stdout);
                usleep((useconds_t) settle_ms * 1000u);
            }
            // h627.5 — §11.131: scal's own teardown is the suspect. On Gaudi2
            // ~Scal_Gaudi2 halts the cores and ~Scal releaseMemoryPools does
            // hlthunk_memory_unmap + munmap of the WHOLE host_shared pool; no
            // stream is quiesced first and ccb[] is never cleared (the vendor
            // notes assume the caller waited: "it is assumed that all the
            // streams are idle"). A PDMA or FW ring read still in flight when
            // that unmap lands is a device read of host memory that no longer
            // decodes — PCIE_ADDR_DEC_ERR. GAUDI_MCARR_NODESTROY=1 skips it and
            // lets the fd close be the teardown.
            if (env_u32("GAUDI_MCARR_NODESTROY", 0) == 0) {
                scal_destroy(sh);
            } else {
                printf("[MCARR] scal_destroy SKIPPED (GAUDI_MCARR_NODESTROY=1): fd close is the teardown\n");
            }
            sh = nullptr;
        }
        // h648: release the hlthunk operand allocation on its own pair, while the
        // fd is still open (the h628 teardown order).
        if (h648_ops_va != 0) {
            hlthunk_memory_unmap(fd, h648_ops_va);
            h648_ops_va = 0;
        }
        if (h648_ops_handle != 0) {
            hlthunk_device_memory_free(fd, h648_ops_handle);
            h648_ops_handle = 0;
        }
        hlthunk_close(fd);
        return rc;
    };

    // ---- 2. the shape and the host reference ------------------------------
    const uint32_t M = env_u32("GAUDI_MMEMAT_M", 512);
    const uint32_t N = env_u32("GAUDI_MMEMAT_N", 5120);
    const uint32_t K = env_u32("GAUDI_MMEMAT_K", 5120);
    const size_t a_elems = (size_t) M * K;
    const size_t b_elems = (size_t) N * K;
    const size_t c_elems = (size_t) M * N;
    const size_t a_bytes = a_elems * 2u, b_bytes = b_elems * 2u, c_bytes = c_elems * 2u;
    // C is sized to the output: the baseline of run 5 (the first arm that
    // reached the launch). The probe gives C 2x, and whether that matters is an
    // OPEN question kept out of this arm so its one variable stays the dynamic
    // chunk (see H627_WORKDIST_DYN).
    const size_t c_alloc = c_bytes;
    // h648: move ONLY the A/B/C operands out of the scal hbm_shared pool into the
    // backend's hlthunk operand class. The CB, recipe image, launch and pdma_rx0
    // read-back stay exactly as the working carrier builds them. One switch.
    const char * h648_ops_env = getenv("GAUDI_H648_OPS");
    // h649: move ONLY the A/B/C operands out of hbm_shared into scal's own
    // `global_hbm` pool (region 0, the 48 GiB vendor operand pool — the pool
    // scal_init's FullPool leaves every later hlthunk allocation no page for,
    // h648). Same one switch: the carrier, the launch and the pdma_rx0 read-back
    // are byte-identical to the working hbm_shared arm. `global` (h649) and
    // `hlthunk` (h648) are mutually exclusive.
    const char * h649_ops_env = getenv("GAUDI_H649_OPS");
    const bool   global_ops   = h649_ops_env != nullptr && strcmp(h649_ops_env, "global") == 0;
    const bool   hlthunk_ops  = !global_ops && h648_ops_env != nullptr &&
                                strcmp(h648_ops_env, "hlthunk") == 0;
    // h627.11: the probes carve A/B/C at fixed offsets inside ONE buffer
    // (h495: A +0x2000, B +0x42000, C +0x62000) and publish them as a single
    // transfer. GAUDI_MCARR_CARVE=probe mirrors that exactly; default stays
    // contiguous.
    const bool   carve_probe = !hlthunk_ops && env_u32("GAUDI_MCARR_CARVE", 0) != 0;
    const size_t b_off = carve_probe ? 0x42000u : ((a_bytes + 15u) & ~(size_t) 15u);
    const size_t a_off = carve_probe ? 0x2000u : 0u;
    const size_t c_off = carve_probe ? 0x62000u : ((b_off + b_bytes + 15u) & ~(size_t) 15u);
    const size_t op_bytes = c_off + c_alloc;
    printf("[MCARR] M=%u N=%u K=%u (A %zu B %zu C %zu fp16, pool %zu B)\n", M, N, K, a_bytes, b_bytes,
           c_bytes, op_bytes);
    if (!hlthunk_ops && op_bytes > OP_CAP) {
        printf("[MCARR FAIL] operands %zu B > %zu B (the 256 MB scal pool minus the image) — no submit made\n",
               op_bytes, OP_CAP);
        return finish(1);
    }

    std::vector<uint16_t> a16(a_elems), b16(b_elems), c16(c_alloc / 2u, 0x7E00u);
    std::vector<float>    ref(c_elems, 0.0f);
    uint32_t              seed = 0x9E3779B9u;
    for (size_t i = 0; i < a_elems; ++i) {
        a16[i] = ggml_fp32_to_fp16(0.5f * mme_lcg(seed));
    }
    for (size_t i = 0; i < b_elems; ++i) {
        b16[i] = ggml_fp32_to_fp16(0.5f * mme_lcg(seed));
    }
    printf("[MCARR] building the host reference GEMM (%zu outputs, K=%u)...\n", c_elems, K);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            const uint16_t * arow = &a16[(size_t) i * K];
            const uint16_t * brow = &b16[(size_t) j * K];
            float            acc  = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += ggml_fp16_to_fp32(arow[k]) * ggml_fp16_to_fp32(brow[k]);
            }
            ref[(size_t) i * N + j] = acc;
        }
    }

    // ---- 3. the production FW FIRST (h289/h295's order) --------------------
    const int init_rc = scal_init(fd, ":/default.json", &sh, nullptr);
    printf("[MCARR] scal_init rc=%d\n", init_rc);
    if (init_rc != 0) {
        printf("[MCARR FAIL] scal_init refused — no submit made\n");
        return finish(1);
    }
    // h627.4 — the ARC0 DCCM block read is OPT-IN so the arm "no DCCM read"
    // exists as one variable. On Gaudi2 the block is mmap'd across the PCIe BAR
    // and read by the host CPU (scal_init_read_dccm), which is a *host→device*
    // PCIe access — the same class as the event every run today faulted on
    // (§11.130: PCIE_ADDR_DEC_ERR is an inbound address-decode error, and the
    // KMD's three known causes never matched). Default ON: nothing changes
    // unless GAUDI_MCARR_FWPRINT=0.
    // h627.26: the ARC0 DCCM block read is OPT-IN and defaults OFF. It is the one
    // device access this rung makes that the fixture that retires never makes,
    // and it is what reset the card after every verdict: adopt8/9/11/12/13 all
    // tore the device down with `PCIE_ADDR_DEC_ERR` while adopt14 -- the same
    // arm, same submit, same PASS, one read removed -- left it clean.
    // GAUDI_MCARR_FWPRINT=1 brings the read back for triage.
    if (env_u32("GAUDI_MCARR_FWPRINT", 0) != 0) {
        mme_print_fw_state("[MCARR] fw after init", fd);
    } else {
        printf("[MCARR] fw print skipped (GAUDI_MCARR_FWPRINT=0): no DCCM block read in this run\n");
    }

    // ---- 4. buffers: ccb + staging from host_shared, image + operands from
    //         hbm_shared (region 9 host window / HBM respectively) -------------
    struct scal_buffer_info {
        void *   pool;
        uint32_t core_address;
        void *   host_address;
        uint64_t device_address;
    };
    void * hp = nullptr, * dp = nullptr, * gp = nullptr;
    void * ccb = nullptr, * stage = nullptr, * region = nullptr, * opbuf = nullptr;
    scal_buffer_info ccb_bi{}, stage_bi{}, reg_bi{}, op_bi{};
    // h649: `global_hbm` is queried only when the operand arm needs it; the
    // region image, rings and staging stay in host_shared / hbm_shared.
    const bool pools_ok = get_pool(sh, "host_shared", &hp) == 0 && hp != nullptr &&
                          get_pool(sh, "hbm_shared", &dp) == 0 && dp != nullptr &&
                          (!global_ops || (get_pool(sh, "global_hbm", &gp) == 0 && gp != nullptr));
    // The rings, staging and recipe image are scal-pool (core-addressable) in
    // every arm; only the operand buffer moves.
    const bool base_ok = pools_ok && alloc_buf(hp, CCB_BYTES, &ccb) == 0 && ccb != nullptr &&
                         alloc_buf(hp, STAGE_BYTES, &stage) == 0 && stage != nullptr &&
                         alloc_buf(dp, REGION_BYTES, &region) == 0 && region != nullptr &&
                         buf_info(ccb, &ccb_bi) == 0 && buf_info(stage, &stage_bi) == 0 &&
                         buf_info(region, &reg_bi) == 0 &&
                         ccb_bi.host_address != nullptr && stage_bi.host_address != nullptr &&
                         reg_bi.core_address != 0 && reg_bi.device_address != 0;
    uint64_t op_dev   = 0;
    bool     alloc_ok = false;
    if (base_ok && hlthunk_ops) {
        // h648: the backend's operand-class allocation, verbatim -- the same
        // hlthunk alloc+map pair `ggml_backend_gaudi_buffer_type_impl::
        // alloc_buffer` uses (h628's `buffer` arm), GGML_PAD'd to 256. One
        // contiguous buffer carved into A/B/C, exactly as the scal pool is.
        const size_t padded = GGML_PAD(op_bytes, 256);
        h648_ops_handle = hlthunk_device_memory_alloc(fd, padded, 0, /*contiguous*/ true, /*shared*/ false);
        h648_ops_va     = h648_ops_handle != 0 ? hlthunk_device_memory_map(fd, h648_ops_handle, 0) : 0;
        op_dev          = h648_ops_va;
        alloc_ok        = h648_ops_handle != 0 && h648_ops_va != 0;
        printf("[MCARR] h648 operands: hlthunk alloc %zu B -> handle 0x%llx VA 0x%llx -> %s\n", padded,
               (unsigned long long) h648_ops_handle, (unsigned long long) h648_ops_va,
               alloc_ok ? "non-zero (the exclusion dissolved)"
                        : "VA 0 (hlthunk memory is NOT available after scal_init)");
    } else if (base_ok && global_ops) {
        // h649: A/B/C from scal's own `global_hbm` pool (region 0). Region 0 is
        // NOT core-addressable (h637), so no core_address is required here -- the
        // MME's four operand bases are 64-bit device VAs, and PDMA addresses by
        // VA too, so the device_address is all the carrier needs.
        alloc_ok = alloc_buf(gp, op_bytes, &opbuf) == 0 && opbuf != nullptr &&
                   buf_info(opbuf, &op_bi) == 0 && op_bi.device_address != 0;
        op_dev   = op_bi.device_address;
    } else if (base_ok) {
        alloc_ok = alloc_buf(dp, op_bytes, &opbuf) == 0 && opbuf != nullptr &&
                   buf_info(opbuf, &op_bi) == 0 && op_bi.core_address != 0 && op_bi.device_address != 0;
        op_dev   = op_bi.device_address;
    }
    if (!alloc_ok) {
        if (global_ops) {
            printf("[MCARR FAIL] scal_allocate_buffer(global_hbm, %zu B) failed (pool %p) — that is the "
                   "finding, no other pool is tried. No submit made\n", op_bytes, gp);
        } else {
            printf("[MCARR FAIL] scal pool/buffers (host %p hbm %p) — if the operand alloc is the one that "
                   "failed, the pool is the shipped 128 MB default: point SCAL_CFG_OVERRIDE_PATH at "
                   "docker-gaudi/scal_patch_256.json (§11.112). No submit made\n", hp, dp);
        }
        return finish(1);
    }
    const uint64_t reg_dev  = reg_bi.device_address;
    const uint32_t reg_core = reg_bi.core_address;
    const uint64_t a_va = op_dev, b_va = op_dev + b_off, c_va = op_dev + c_off;
    const char * op_pool = hlthunk_ops ? "hlthunk" : (global_ops ? "global_hbm" : "hbm_shared");
    printf("[MCARR] region dev 0x%llx core 0x%08x | operands dev 0x%llx core 0x%08x (%s) | "
           "A 0x%llx B 0x%llx C 0x%llx\n",
           (unsigned long long) reg_dev, reg_core, (unsigned long long) op_dev,
           hlthunk_ops ? 0u : op_bi.core_address, op_pool,
           (unsigned long long) a_va, (unsigned long long) b_va, (unsigned long long) c_va);
    if (global_ops) {
        printf("[MCARR] h649 operands from scal global_hbm: pool %p dev 0x%llx | A 0x%llx B 0x%llx C 0x%llx\n",
               gp, (unsigned long long) op_dev, (unsigned long long) a_va, (unsigned long long) b_va,
               (unsigned long long) c_va);
    }
    printf("[MCARR] ccb core 0x%08x host %p | stage dev 0x%llx host %p\n", ccb_bi.core_address,
           ccb_bi.host_address, (unsigned long long) stage_bi.device_address, stage_bi.host_address);

    // ---- 5. scal's compute0 stream + completion group ----------------------
    void *                cg = nullptr;
    void *                st = nullptr;
    h295_scal_cg_info     cgi{};
    h295_scal_stream_info si{};
    const int cg_rc    = get_cg(sh, "compute_completion_queue0", &cg);
    const int cgi_rc   = (cg_rc == 0 && cg != nullptr) ? cg_info(cg, &cgi) : -1;
    const int st_rc    = get_stream(sh, "compute0", &st);
    const int prio_rc  = (st_rc == 0 && st != nullptr) ? stream_prio(st, 1 /*SCAL_HIGH_PRIORITY*/) : -1;
    const int buf_rc   = (st_rc == 0 && st != nullptr) ? stream_setbuf(st, ccb) : -1;
    const int sinfo_rc = (buf_rc == 0) ? stream_info(st, &si) : -1;
    printf("[MCARR] cg rc=%d idx=%u | stream rc=%d prio=%d setbuf=%d info=%d sub_align=%u cmd_align=%u\n",
           cg_rc, cgi.index_in_scheduler, st_rc, prio_rc, buf_rc, sinfo_rc, si.submission_alignment,
           si.command_alignment);
    if (cg_rc != 0 || cg == nullptr || cgi_rc != 0 || st_rc != 0 || st == nullptr || buf_rc != 0 ||
        sinfo_rc != 0) {
        printf("[MCARR FAIL] scal compute0 stream / completion group — no submit made\n");
        return finish(1);
    }

    // ---- 5b. the d2h stream (h627.22) --------------------------------------
    // A PDMA_DEV2HOST transfer is its own engine group (SCAL_PDMA_RX_GROUP = 6)
    // with its own stream and its own completion queue in the shipped scal config
    // (configs/gaudi2/default.json: `pdma_rx` at :283, `pdma_rx_completion_queue`
    // at :964). A group-6 packet submitted on compute0 and awaited on the COMPUTE
    // completion group never completes -- measured twice today (adopt8/adopt9).
    // scal has no memcpy API (scal.h has no copy entry point), so the packet is
    // built here exactly as BatchedPdmaTransferPkt::buildScal builds it
    // (scal/src/infra/packets/common/sched_pkts.cpp:239-273).
    void *                st_rx = nullptr, * cg_rx = nullptr, * ccb_rx = nullptr;
    h295_scal_cg_info     cgi_rx{};
    h295_scal_stream_info si_rx{};
    scal_buffer_info      ccb_rx_bi{};
    bool                  rx_ok = env_u32("GAUDI_MCARR_NORX", 0) == 0 &&
                                 alloc_buf(hp, CCB_BYTES, &ccb_rx) == 0 && ccb_rx != nullptr;
    if (rx_ok) {
        rx_ok = buf_info(ccb_rx, &ccb_rx_bi) == 0 && ccb_rx_bi.host_address != nullptr;
    }
    // the config declares the stream by prefix (`"name_prefix": "pdma_rx"`) and
    // scal instantiates one per index, so the handle names are `pdma_rx0` ... --
    // scal_basic_flow.cpp asks for "pdma_tx0" the same way.
    const char * rx_name = nullptr;
    if (rx_ok) {
        static const char * const cand[] = { "pdma_rx0", "pdma_rx" };
        for (const char * nm : cand) {
            if (get_stream(sh, nm, &st_rx) == 0 && st_rx != nullptr) {
                rx_name = nm;
                break;
            }
        }
        rx_ok = rx_name != nullptr;
    }
    if (rx_ok) {
        rx_ok = stream_setbuf(st_rx, ccb_rx) == 0;
    }
    if (rx_ok) {
        rx_ok = stream_info(st_rx, &si_rx) == 0;
    }
    if (rx_ok) {
        rx_ok = get_cg(sh, "pdma_rx_completion_queue0", &cg_rx) == 0 && cg_rx != nullptr;
    }
    if (rx_ok) {
        rx_ok = cg_info(cg_rx, &cgi_rx) == 0;
    }
    if (rx_ok) {
        memset(ccb_rx_bi.host_address, 0, CCB_BYTES);
    }
    printf("[MCARR] d2h stream '%s': %s (cg idx %u, sub_align %u) | ccb_rx core 0x%08x\n",
           rx_name != nullptr ? rx_name : "-", rx_ok ? "READY" : "unavailable",
           cgi_rx.index_in_scheduler, si_rx.submission_alignment, ccb_rx_bi.core_address);

    // ---- 6. the seam's plan + bound operands + both 768-B CBs --------------
    const uint32_t sob32 =
        (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(GAUDI2_QID_DCORE0_MME_0_0), 0x400) & 0xFFFFFFFFull);
    ggml::gaudi::mme::desc_shape    shape = { M, N, K };
    ggml::gaudi::mme::seam_operands ops   = { a_va, b_va, c_va, sob32, true };
    ggml::gaudi::mme::seam_plan     plan;
    std::string                     err;
    if (!ggml::gaudi::mme::plan_fp16_abt_pair(shape, reg_dev + RECIPE_OFF, 0x820, nullptr, 0, &plan, &err)) {
        printf("[MCARR FAIL] descriptor plan: %s — no submit made\n", err.c_str());
        return finish(1);
    }
    // h627.7 — the pinned-golden arm (§11.133). Load the 182-dword descriptor
    // from a h556 golden file instead of using what the generator just wrote,
    // then bind it exactly as the generated one is bound. One variable: the CB's
    // contents. The golden is engine 0's; both engines get it, which is fine for
    // the fault question (the second half of C would be a duplicate) and is
    // stated in the output.
    if (const char * gold = getenv("GAUDI_MCARR_GOLDEN_CB"); gold != nullptr && gold[0] != '\0') {
        FILE *   f   = fopen(gold, "r");
        unsigned got = 0;
        if (f != nullptr) {
            char line[128];
            while (fgets(line, sizeof(line), f) != nullptr) {
                unsigned i = 0, v = 0;
                if (sscanf(line, "d%u %x", &i, &v) == 2 && i < ggml::gaudi::mme::desc_dwords) {
                    plan.desc[0][i] = v;
                    ++got;
                }
            }
            fclose(f);
        }
        if (got < ggml::gaudi::mme::desc_dwords) {
            printf("[MCARR FAIL] golden CB %s: %u/%u dwords — no submit made\n", gold, got,
                   ggml::gaudi::mme::desc_dwords);
            return finish(1);
        }
        memcpy(plan.desc[1], plan.desc[0], ggml::gaudi::mme::desc_bytes);
        printf("[MCARR] CB from GOLDEN %s (%u dwords, engine 0's in both chunks), binding next\n", gold, got);
    }
    if (!ggml::gaudi::mme::bind_seam_operands(&plan, ops, &err)) {
        printf("[MCARR FAIL] operand binding: %s — no submit made\n", err.c_str());
        return finish(1);
    }
    std::vector<uint8_t> image(REGION_BYTES, 0);
    // h627.11 (§11.136): ADOPTION. Seed the image from the h340 carrier file the
    // probes publish, then overwrite only the lists and the CBs exactly as they
    // do. That leaves 0x8000..0x8400 (where our synthesised image had a 36-B
    // WorkDist blob) holding the carrier's own bytes -- the one part of the
    // image no arm has yet taken from a state that retires.
    bool carrier_image = false;
    if (const char * img_path = getenv("GAUDI_MCARR_IMAGE");
        img_path != nullptr && img_path[0] != '\0') {
        FILE * f = fopen(img_path, "rb");
        size_t n = 0;
        if (f != nullptr) {
            n = fread(image.data(), 1, image.size(), f);
            fclose(f);
        }
        if (n != image.size()) {
            printf("[MCARR FAIL] carrier image %s: %zu/%zu B - no submit made\n", img_path, n, image.size());
            return finish(1);
        }
        carrier_image = true;
        printf("[MCARR] image seeded from CARRIER %s (%zu B)\n", img_path, n);
        // h627.18 (§11.138): the carrier FILE is the PRISTINE capture, and the
        // probe never publishes it as-is. Its static descriptors still carry the
        // image's original shape -- `size=128 offset=0x20` -- and the probe
        // PATCHES both of them at runtime to point at the 768-B CB it just built
        // (h495_sob_probe.c, "verify the captured static descriptor": sd size ->
        // CB_LEN, so -> CB_AOFF; then, for the two-chunk list, a copy of chunk 0
        // at +0x100 with cpu_index 1 and so -> CB_AOFF+0x400).
        //
        // Every arm from `adopt` to `adopt7` published the file's bytes with only
        // the CBs overwritten, so the engine was told to execute a 128-B chunk at
        // recipe+0x20 and its second chunk was all zeros -- neither is the CB. That
        // is the "undefined OPCODE, qid 16" the KMD named on the adopt7 run: the
        // CP was handed a chunk that is not a launch program.
        if (env_u32("GAUDI_MCARR_PRISTINE_STA", 0) == 0) {
            constexpr uint32_t CB_AOFF = 0x820u;
            uint32_t           sd0, so0;
            memcpy(&sd0, image.data() + STAT_OFF + 4, 4);
            memcpy(&so0, image.data() + STAT_OFF + 8, 4);
            const uint32_t sd0_was = sd0, so0_was = so0;
            sd0 = (sd0 & ~(0xFFu << 8));  // chunk 0 -> cpu_index 0 (explicit)
            sd0 = (sd0 & ~(0x1FFFu << 16)) | ((ggml::gaudi::mme::mme_cb_bytes & 0x1FFFu) << 16);
            so0 = CB_AOFF;
            memcpy(image.data() + STAT_OFF + 4, &sd0, 4);
            memcpy(image.data() + STAT_OFF + 8, &so0, 4);
            // chunk 1: the second physical engine, one CB stride on
            memcpy(image.data() + STAT_OFF + 0x100, image.data() + STAT_OFF, 0x100);
            uint32_t sd1, so1;
            memcpy(&sd1, image.data() + STAT_OFF + 0x104, 4);
            memcpy(&so1, image.data() + STAT_OFF + 0x108, 4);
            sd1 = (sd1 & ~(0xFFu << 8)) | (1u << 8);
            sd1 = (sd1 & ~(0x1FFFu << 16)) | ((ggml::gaudi::mme::mme_cb_bytes & 0x1FFFu) << 16);
            so1 = CB_AOFF + 0x400u;
            memcpy(image.data() + STAT_OFF + 0x104, &sd1, 4);
            memcpy(image.data() + STAT_OFF + 0x108, &so1, 4);
            printf("[MCARR] static descriptors PATCHED: chunk0 %08x/0x%x -> %08x/0x%x | "
                   "chunk1 %08x/0x%x (cpu 1)\n",
                   sd0_was, so0_was, sd0, so0, sd1, so1);
        } else {
            printf("[MCARR] static descriptors LEFT PRISTINE (GAUDI_MCARR_PRISTINE_STA=1): "
                   "size=128 offset=0x20, chunk 1 zeros -- the adopt..adopt7 shape\n");
        }
    }
    for (uint32_t e = 0; e < ggml::gaudi::mme::engine_nr; ++e) {
        uint8_t        cb[ggml::gaudi::mme::mme_cb_bytes] = {};
        const uint32_t n = ggml::gaudi::mme::build_mme_cb(cb, sizeof(cb), plan.desc[e]);
        if (n != ggml::gaudi::mme::mme_cb_bytes) {
            printf("[MCARR FAIL] CB build (engine %u) — no submit made\n", e);
            return finish(1);
        }
        memcpy(image.data() + (e == 0 ? CB0_OFF : CB1_OFF), cb, n);
    }
    // h627.11: with the carrier image seeded, the LISTS come from it too (the
    // probe publishes the carrier's own dynamic chunk and static pair; ours
    // is the WorkDist variant, which carries a sched_dma at address index 2
    // that form A does not register). Only the CBs are overwritten.
    if (!carrier_image) {
        memcpy(image.data() + DYN_OFF, H627_WORKDIST_DYN, sizeof(H627_WORKDIST_DYN));
        // the sched_dma's target: base index 2, offset 0 -> the recipe base, which
        // is where the blob sits (h402 :1173 passes recipe_base = region+0x8000)
        memcpy(image.data() + RECIPE_OFF, H627_WORKDIST_CTXT, sizeof(H627_WORKDIST_CTXT));
        if (ecb::build_static_pair_2chunk(image.data() + STAT_OFF, REGION_BYTES - STAT_OFF,
                                          ggml::gaudi::mme::mme_cb_bytes,
                                          RECIPE_IDX_PATCHING, 0x820) == 0) {
            printf("[MCARR FAIL] ECB list build — no submit made\n");
            return finish(1);
        }
    }

    printf("[MCARR] plan: cb0 0x%llx cb1 0x%llx bytes %u | dyn core 0x%08x stat core 0x%08x | "
           "desc md5 %s %s\n",
           (unsigned long long) plan.cb_va[0], (unsigned long long) plan.cb_va[1], plan.cb_bytes,
           reg_core + DYN_OFF, reg_core + STAT_OFF, plan.md5[0], plan.md5[1]);

    uint8_t * P = (uint8_t *) ccb_bi.host_address;
    uint8_t * S = (uint8_t *) stage_bi.host_address;
    // h627.15: the probes never zero their ring; a zero dword is opcode 0 (the
    // "undefined OPCODE / invalid packet id 0" class of h284/h220), and the FW
    // reads the CCB in 256-B windows. GAUDI_MCARR_NOMEMSET=1 skips the wipe.
    if (env_u32("GAUDI_MCARR_NOMEMSET", 0) == 0) {
        memset(P, 0, CCB_BYTES);
    } else {
        printf("[MCARR] CCB NOT zeroed (GAUDI_MCARR_NOMEMSET=1)\n");
    }
    unsigned off    = 0;
    unsigned target = 0;
    // h627.9 (§11.136): the fixture submits the PDMA chunks AND the launch in
    // ONE scal_stream_submit (304 B, pi=304); this rung submits each chunk
    // separately and the launch as a sixth submit. That is the last structural
    // difference between a launch that retires and one that faults.
    const bool one_submit = env_u32("GAUDI_MCARR_ONE_SUBMIT", 0) != 0;
    unsigned nr     = 0;
    const unsigned align = si.command_alignment ? si.command_alignment : 256u;
    const unsigned psz   = (unsigned) sizeof(h295_pdma_pkt);

    // one PDMA transfer + one cg-signal packet per submit (h289 §11.51)
    auto pdma_chunk = [&](const uint8_t * src, uint64_t dst, uint32_t len, const char * tag) -> bool {
        unsigned c = 0;
        while (c < len) {
            const unsigned n = (len - c < STAGE_BYTES) ? (len - c) : (uint32_t) STAGE_BYTES;
            memcpy(S, src + c, n);
            auto place = [&]() {
                if ((off % align) + psz <= align) {
                    return;
                }
                const unsigned rem = align - (off % align);
                memset(P + off, 0, rem);
                if (rem >= 4) {
                    const uint32_t nop = sched_nop_word((rem - 4) / 4);
                    memcpy(P + off, &nop, 4);
                }
                off += rem;
            };
            place();
            h295_pdma_pkt * t = (h295_pdma_pkt *) (P + off);
            memset(t, 0, psz);
            t->d0            = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_TX_DATA << 5);
            t->d1            = 1u << 18;  // batch_count = 1
            t->src_addr      = stage_bi.device_address;
            t->dst_addr      = dst + c;
            t->transfer_size = n;
            off += psz;
            place();
            h295_pdma_pkt * b = (h295_pdma_pkt *) (P + off);
            memset(b, 0, psz);
            b->d0       = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_TX_DATA << 5) | (1u << 10);
            b->d1       = 1u << 18;
            b->pay_addr = cgi.index_in_scheduler;
            off += psz;

            target++;
            const int rc = one_submit ? 0 : stream_submit(st, off, si.submission_alignment);
            const int w  = one_submit ? 0 : ((rc == 0) ? cg_wait(cg, target, 5000000) : -99);
            // X1 (§11.128): NO read-back. A publish is witnessed only by its
            // submit + completion credit; the result comes back by a PDMA d2h
            // copy below, never by HL_DEBUG_OP_READBLOCK.
            const bool ok = (rc == 0 && w == 0);
            printf("[MCARR] pdma %-7s #%u dst=0x%llx+0x%05x len=%u submit=%d wait=%d pi=%u\n", tag, nr,
                   (unsigned long long) dst, c, n, rc, w, off);
            nr++;
            if (!ok) {
                return false;
            }
            c += n;
        }
        return true;
    };

    // h627.1 — the probe's publish shape, exactly: TWO 2048-B entries at +0x8000
    // and +0x8800 (h402 :1110-1116; its logs read `img-chunk #0 dst=+0x08000
    // len=2048`). The first arm published the same bytes as ONE 64 KiB entry at
    // +0, which no carrier in this line has ever done. Everything else is
    // unchanged, so this run moves exactly one thing.
    {
        constexpr uint32_t IMG_CHUNK  = 2048u;
        constexpr uint32_t IMG_OFF[2] = { 0x8000u, 0x8800u };
        bool               image_ok   = true;
        for (uint32_t c : IMG_OFF) {
            if (!pdma_chunk(image.data() + c, reg_dev + c, IMG_CHUNK, "img-chunk")) {
                image_ok = false;
                break;
            }
        }
        if (!image_ok) {
            printf("[MCARR FAIL] image did not land — no launch\n");
            return finish(1);
        }
    }

    // ---- 7. X1: NO debug read before the launch -----------------------------
    // §11.128: every faulting run read pooled HBM through HL_DEBUG_OP_READBLOCK
    // before it dispatched, and that path translates only a request's FIRST
    // dword then reads size/4 consecutive dwords from phys+i*4, driving the
    // FW-owned DRAM BAR per dword (§11.123.3). The §11.120 discriminator is now
    // checked on the bytes we BUILT and PUBLISHED (the image), not on a re-read
    // of the device.
    {
        uint64_t d[4] = {};
        memcpy(&d[0], image.data() + CB0_OFF + 8, 8);
        memcpy(&d[1], image.data() + CB0_OFF + 16, 8);
        memcpy(&d[2], image.data() + CB0_OFF + 24, 8);
        memcpy(&d[3], image.data() + CB0_OFF + 32, 8);
        const uint64_t cout1 = c_va + 2ull * N;  // the odd-row phase (bind_seam_operands)
        const bool     bound = d[0] == cout1 && d[1] == c_va && d[2] == a_va && d[3] == b_va;
        printf("[MCARR] CB0 bases (as built) C1=0x%llx C0=0x%llx A=0x%llx B=0x%llx | want "
               "0x%llx 0x%llx 0x%llx 0x%llx -> %s\n",
               (unsigned long long) d[0], (unsigned long long) d[1], (unsigned long long) d[2],
               (unsigned long long) d[3], (unsigned long long) cout1, (unsigned long long) c_va,
               (unsigned long long) a_va, (unsigned long long) b_va,
               bound ? "BOUND" : "WRONG (the operand patch did not land as built)");
        if (!bound) {
            printf("[MCARR FAIL] operand bases are not bound — no launch\n");
            return finish(1);
        }
    }

    if (carve_probe) {
        const size_t total = 0x62000u + c_bytes;
        std::vector<uint8_t> ops(total, 0);
        memcpy(ops.data() + a_off, a16.data(), a_bytes);
        memcpy(ops.data() + b_off, b16.data(), b_bytes);
        memcpy(ops.data() + c_off, c16.data(), c_bytes);
        if (!pdma_chunk(ops.data(), reg_dev, (uint32_t) total, "operands")) {
            printf("[MCARR FAIL] operands did not land - no launch\n");
            return finish(1);
        }
    } else if (env_u32("GAUDI_MCARR_OPONE", 0) != 0) {
        // h627.13: the fixture publishes its operands as ONE transfer. A/B/C are
        // already contiguous in this carve, so publish them in one chunk -- that
        // makes the submission 3 chunks like the fixture's (216 B) and shrinks
        // the ring pad from 148 B to 8 B.
        std::vector<uint8_t> ops((size_t) c_off + c_alloc, 0);
        memcpy(ops.data() + a_off, a16.data(), a_bytes);
        memcpy(ops.data() + b_off, b16.data(), b_bytes);
        memcpy(ops.data() + c_off, c16.data(), c_alloc);
        if (!pdma_chunk(ops.data(), op_dev, (uint32_t) ops.size(), "operands")) {
            printf("[MCARR FAIL] operands did not land - no launch\n");
            return finish(1);
        }
    } else if (!pdma_chunk((const uint8_t *) a16.data(), a_va, (uint32_t) a_bytes, "A") ||
               !pdma_chunk((const uint8_t *) b16.data(), b_va, (uint32_t) b_bytes, "B") ||
               !pdma_chunk((const uint8_t *) c16.data(), c_va, (uint32_t) c_alloc, "C-in")) {
        printf("[MCARR FAIL] operands did not land - no launch\n");
        return finish(1);
    }

    // ---- 8. the launch, submitted on compute0 ------------------------------
    // h627.12: pad to the 256-B window with a sched NOP, never with zeros.
    // `ring_place()` in the probes does exactly this, and h284/h220 already
    // recorded what a zero dword is in a ring: opcode 0, "undefined OPCODE" /
    // invalid packet id 0. Every launch this rung made had a run of zeros here
    // (148 B in the tiny runs, 40 B in carve) -- the padding, not the launch.
    // h627.16: the fixture does NOT align the launch to a 256-B window -- it
    // appends packets at the running offset and pads only where a packet would
    // straddle one (`ring_place`), so its 304-B program starts at 216 and carries
    // an 8-B NOP at 248. GAUDI_MCARR_RINGPLACE=1 reproduces that packing; the
    // default keeps the align-to-window behaviour.
    const bool ringplace = env_u32("GAUDI_MCARR_RINGPLACE", 0) != 0;
    if (!ringplace && (off % align) != 0) {
        const unsigned rem = align - (off % align);
        memset(P + off, 0, rem);
        if (rem >= 4) {
            const uint32_t nop = sched_nop_word((rem - 4) / 4);
            memcpy(P + off, &nop, 4);
        }
                printf("[MCARR] ring pad %u B -> a sched NOP (0x%08x)\n", rem, sched_nop_word((rem - 4) / 4));
        off += rem;
    }
    ecb::compute_launch launch = {};
    launch.recipe_base                      = reg_dev + RECIPE_OFF;
    launch.recipe_base_index                = RECIPE_IDX_PATCHING;
    launch.engine_group                     = SCHED_GROUP_MME_COMPUTE;
    launch.dynamic_list_core_addr           = reg_core + DYN_OFF;
    launch.static_list_core_addr            = reg_core + STAT_OFF;
    launch.static_list_bytes                = 2 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    launch.dynamic_list_bytes               = ecb::DYNAMIC_LIST_SIZE_2CHUNK;
    launch.static_ecb_list_eng_offset_chunks = 1;
    launch.single_static_chunk              = 1;
    launch.barriers.present                        = 1;
    launch.barriers.alloc.comp_group_index         = cgi.index_in_scheduler;
    launch.barriers.alloc.target_value             = 5;
    launch.barriers.alloc.rel_so_set               = 0;  // E1: allocate, the release frees
    launch.barriers.alloc.allocate_so_set          = 1;
    launch.barriers.alloc.num_engine_group_type    = 1;
    launch.barriers.alloc.engine_group_type[0]     = SCHED_GROUP_MME_COMPUTE;
    launch.barriers.dispatch.num_engine_group_type = 1;
    launch.barriers.dispatch.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;
    launch.e1.present              = 1;
    // h627.10: form A = the probes' own launch (one recipe base, no release
    // barrier). GAUDI_MCARR_FORM_A=1 selects it; E1 stays the default.
    launch.e1.form_a               = env_u32("GAUDI_MCARR_FORM_A", 0) != 0;
    launch.e1.recipe_base2         = launch.recipe_base;
    launch.e1.recipe_base_index2   = RECIPE_IDX_DYNAMIC;   // 2 = ARC_FW_IDX_DYNAMIC_ADDR_BASE
    launch.e1.release_cg_index     = cgi.index_in_scheduler;
    launch.e1.release_target_value = 5;
    // form A (one recipe base, no release barrier) is 20 B shorter than E1
    const uint32_t want_np = launch.e1.form_a ? (ecb::LAUNCH_PROGRAM_E1_SIZE - 20u)
                                              : ecb::LAUNCH_PROGRAM_E1_SIZE;
    // h627.27: a repeat launch. GAUDI_MCARR_REPS=N emits rep 0 in full and N-1
    // following reps WITHOUT the alloc unit or the release barrier — the shape
    // the fixture's append_launch_formA emits (with_alloc = r == 0) and whose
    // completion delta it measures as N (h495_sob_probe.c:1567, 1963).
    const uint32_t reps = std::max<unsigned>(1u, env_u32("GAUDI_MCARR_REPS", 1));






    // MEASURED (h627.28): the credit count is NOT stable -- 512x256x256 gave 2
    // above the staging and 512x5120x5120 gave 1, because both barriers write
    // the same SOB value and the second write does not increment. The fixture
    // has always waited for exactly ONE credit per submission (delta 1) and that
    // is the only contract that holds at every shape.
    const uint32_t launch_credits = 1u;
    uint32_t np;
    if (ringplace) {
        // build into a scratch, then place packet by packet with straddle padding.
        // h627.17: `off` ends up PAST the programme, so np must be the span it
        // actually covered and `off` must be rewound to the first byte — the
        // submit below is `off + np` and the hex print is at `off`. The h627.16
        // arm got both wrong: it placed an 88-B programme at 216..304 and then
        // submitted 384 B, so the last 80 B of every ring-place run were
        // untouched ring (zeros = opcode 0) instead of the fixture's 304-B PI.
        // packet sizes per rep: recipe, NOP, [alloc], dispatch, barrier, fence, [release]
        const unsigned sz_full[7]  = { 24u, 8u, 12u, 12u, 8u, 4u, 12u };  // alloc + release, 80
        const unsigned sz_anr[6]   = { 24u, 8u, 12u, 12u, 8u, 4u };        // alloc only,    68
        const unsigned sz_rel[6]   = { 24u, 8u, 12u, 8u, 4u, 12u };        // release only,  68
        const unsigned sz_rep[5]   = { 24u, 8u, 12u, 8u, 4u };             // neither,       56
        const unsigned sz_forma[6] = { 16u, 8u, 12u, 12u, 8u, 4u };        // form A (one base), 60
        const uint32_t prog_start = off;
        unsigned       n = 0, npad = 0;
        for (uint32_t rep = 0; rep < reps; ++rep) {
            ecb::compute_launch lr    = launch;
            lr.e1.rep_following       = rep == 0 ? 0u : 1u;
            // the single alloc unit goes in rep 0; the single release goes after
            // the LAST dispatch (h627.27, measured: a release in rep 0 credits the
            // completion group while the later reps are still queued)
            lr.e1.skip_release        = (reps > 1 && rep + 1 < reps) ? 1u : 0u;
            const bool     have_alloc   = rep == 0;
            const bool     have_release = lr.e1.skip_release == 0 && !lr.e1.form_a;
            // form A is ONE base and no release: 16 + 8 + [12] + 12 + 8 + 4
            const uint32_t want_rep = lr.e1.form_a ? (16u + 8u + 12u + 12u + 8u + 4u)
                                                   : ecb::LAUNCH_PROGRAM_E1_REP_SIZE +
                                                         (have_alloc ? ecb::E1_ALLOC_BYTES : 0u) +
                                                         (have_release ? ecb::E1_ALLOC_BYTES : 0u);
            uint8_t           tmp[128] = {};
            const uint32_t    n_tmp    = ecb::build_compute_launch(tmp, sizeof(tmp), lr);
            if (n_tmp != want_rep) {
                printf("[MCARR FAIL] launch build rep %u (%u B, want %u) — no launch\n", rep, n_tmp,
                       want_rep);
                return finish(1);
            }
            const unsigned * sz  = lr.e1.form_a ? sz_forma
                                 : have_alloc   ? (have_release ? sz_full : sz_anr)
                                                : (have_release ? sz_rel : sz_rep);
            const unsigned   npk = lr.e1.form_a ? 6u
                                 : have_alloc   ? (have_release ? 7u : 6u)
                                                : (have_release ? 6u : 5u);
            unsigned         so  = 0;
            for (unsigned k = 0; k < npk; ++k) {
                if ((off % align) + sz[k] > align) {
                    const unsigned rem = align - (off % align);
                    memset(P + off, 0, rem);
                    if (rem >= 4) {
                        const uint32_t nop = sched_nop_word((rem - 4) / 4);
                        memcpy(P + off, &nop, 4);
                    }
                    printf("[MCARR] ring pad %u B -> a sched NOP (0x%08x)\n", rem, sched_nop_word((rem - 4) / 4));
                    off += rem;
                    npad += rem;
                }
                memcpy(P + off, tmp + so, sz[k]);
                off += sz[k];
                so += sz[k];
                n += sz[k];
            }
        }
        np  = off - prog_start;  // packets + straddle pads: the span to submit
        off = prog_start;        // ... and the first byte of it
        printf("[MCARR] ring-place: %u B span, %u B of packets in %u rep(s) + %u B of straddle NOP\n", np,
               n, reps, npad);
    } else {
        np = ecb::build_compute_launch(P + off, CCB_BYTES - off, launch);
        if (np != want_np) {
            printf("[MCARR FAIL] launch build (%u B, want %u) — no launch\n", np, want_np);
            return finish(1);
        }
        if (reps != 1) {
            printf("[MCARR FAIL] GAUDI_MCARR_REPS=%u needs GAUDI_MCARR_RINGPLACE=1 — no launch\n", reps);
            return finish(1);
        }
    }
    printf("[MCARR] E1 program %u B at ring+0x%x:", np, off);
    for (uint32_t i = 0; i < np; ++i) {
        printf(" %02x", P[off + i]);
    }
    printf("\n");

    // the witness surface (same two bases rung_mme_mulmat reads)
    struct wit {
        uint64_t     base;
        uint32_t     off;
        const char * name;
    };
    const wit ww[] = { { MME_CTRL_LO, 0x000, "MME_CTRL" }, { MME_CTRL_LO, 0x004, "MME_CMD" },
                       { MME_CTRL_LO, 0x008, "desc0" },    { QMAN_QM_BASE, 0xA1B0, "CQ_TSZ" },
                       { QMAN_QM_BASE, 0x0A1C4, "CQ_PTR" }, { QMAN_QM_BASE, 0xA080, "PQ_PI" },
                       { QMAN_QM_BASE, 0x0A090, "PQ_CI" } };
    uint32_t before[sizeof(ww) / sizeof(ww[0])] = {};
    // X1 (§11.128): the pre-launch witness is DELETED. It was seven
    // HL_DEBUG_OP_READBLOCK calls immediately before the dispatch, and every
    // faulting run in this line had debug reads there. The post-launch read
    // stays: nothing follows it, so it cannot corrupt a later operation.
    (void) before;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int lrc = stream_submit(st, off + np, si.submission_alignment);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double submit_ms = (double) (t1.tv_sec - t0.tv_sec) * 1e3 + (double) (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("[MCARR] launch submit rc=%d pi=%u (%.4f ms)\n", lrc, off + np, submit_ms);
    fflush(stdout);

    int                    lw     = -99;
    unsigned long long     wall   = 0;
    if (lrc == 0) {
        const auto ws = std::chrono::steady_clock::now();
        lw            = cg_wait(cg, target + launch_credits, 5000000);  // target PDMA signals + the launch credits
        wall          = (unsigned long long) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - ws)
                    .count();
    }
    printf("[MCARR] launch wait rc=%d (target %u) wall %llu us\n", lw, target + launch_credits, wall);
    // h627.27: how many completion credits did N dispatches actually produce,
    // and WHEN? Probe forward one target at a time and time each arrival. With
    // the release after the last dispatch, the second credit is the only
    // evidence that reps 1..N-1 ran at all.
    if (lrc == 0) {
        for (uint32_t k = 1; k <= 8u; ++k) {
            const auto t1  = std::chrono::steady_clock::now();
            const bool got = cg_wait(cg, target + k, 2000000) == 0;
            const unsigned long long us = (unsigned long long) std::chrono::duration_cast<
                    std::chrono::microseconds>(std::chrono::steady_clock::now() - t1).count();
            printf("[MCARR] credit +%u: %s after %llu us\n", k, got ? "arrived" : "TIMEOUT", us);
            if (!got) {
                break;
            }
        }
    }
    // h627.20: the ring's producer index must NEVER go backwards. `off` still
    // points at the first byte of the launch programme (the ring-place branch
    // rewinds it so `off + np` names its end); everything after this point has to
    // start at that end, or the next submit's PI (292 in the adopt8/adopt9 runs)
    // lands behind the 304 the launch already published and the d2h silently
    // returns the host stage's stale copy of the input.
    off += np;
    target += launch_credits;  // per submission, not per dispatch
    uint32_t after[sizeof(ww) / sizeof(ww[0])] = {};
    for (size_t i = 0; i < sizeof(ww) / sizeof(ww[0]); ++i) {
        gaudi_cfg_read(fd, ww[i].base + ww[i].off, &after[i]);
    }
    printf("[MCARR] witness after:");
    for (size_t i = 0; i < sizeof(ww) / sizeof(ww[0]); ++i) {
        printf(" %s=0x%08x", ww[i].name, after[i]);
    }
    printf("\n");

    // ---- 9. C read back BY PDMA (d2h) and compared -------------------------
    // §11.123.2: an HBM pool buffer has no CPU mapping on Gaudi2, and the KMD's
    // debug read is unsound; production copies results out with
    // MEMCOPY_DRAM_TO_HOST. So C comes back on the same compute0 stream, PDMA_RX
    // (engine group 6), into the host_shared stage, and is compared there.
    std::vector<uint16_t> got(c_elems, 0);
    // h627.20: one d2h helper, used for C and for the control below. The control
    // matters: A is published from `a16` and no engine writes it, so a d2h of A
    // MUST return `a16` byte for byte. If it does not, a verdict on C is
    // measuring the copy, not the engine.
    std::vector<uint8_t> a_back(a_bytes, 0);
    auto d2h = [&](uint64_t src_va, uint8_t * dst, size_t bytes, const char * tag) -> bool {
        unsigned c = 0;
        bool     ok = true;
        while (ok && c < bytes) {
            const unsigned n = (bytes - c < (size_t) STAGE_BYTES) ? (uint32_t) (bytes - c)
                                                                 : (uint32_t) STAGE_BYTES;
            auto place = [&]() {
                if ((off % align) + psz <= align) {
                    return;
                }
                const unsigned rem = align - (off % align);
                memset(P + off, 0, rem);
                if (rem >= 4) {
                    const uint32_t nop = sched_nop_word((rem - 4) / 4);
                    memcpy(P + off, &nop, 4);
                }
                off += rem;
            };
            place();
            h295_pdma_pkt * t = (h295_pdma_pkt *) (P + off);
            memset(t, 0, psz);
            t->d0            = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_RX << 5);
            t->d1            = 1u << 18;
            t->src_addr      = src_va + c;                   // HBM (device VA)
            t->dst_addr      = stage_bi.device_address;      // host_shared window
            t->transfer_size = n;
            off += psz;
            place();
            h295_pdma_pkt * b = (h295_pdma_pkt *) (P + off);
            memset(b, 0, psz);
            b->d0       = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_RX << 5) | (1u << 10);
            b->d1       = 1u << 18;
            b->pay_addr = cgi.index_in_scheduler;
            off += psz;

            const int rc = stream_submit(st, off, si.submission_alignment);
            target++;
            const int w = (rc == 0) ? cg_wait(cg, target, 5000000) : -99;
            ok          = (rc == 0 && w == 0);
            printf("[MCARR] pdma %-7s dst=0x%llx+0x%05x len=%u submit=%d wait=%d pi=%u\n", tag,
                   (unsigned long long) src_va, c, n, rc, w, off);
            if (ok) {
                memcpy(dst + c, S, n);
            }
            c += n;
        }
        if (!ok) {
            printf("[MCARR FAIL] %s read-back by PDMA\n", tag);
        }
        return ok;
    };
    // h627.22: the d2h the backend will actually use -- PDMA_RX on scal's own
    // `pdma_rx` stream, signalled to `pdma_rx_completion_queue0`.
    // `off_r`/`rx_target` live OUTSIDE the lambda: the ring's PI and the
    // completion group are per-stream state that spans calls. Resetting them per
    // call made the second transfer re-submit at a PI the FW had already
    // consumed, which "completed" instantly and left the previous copy in the
    // stage (the A control's 0.8% match).
    unsigned rx_off = 0;
    uint64_t rx_target = 0;
    auto rx_d2h = [&](uint64_t src_va, uint8_t * dst, size_t bytes, const char * tag) -> bool {
        if (!rx_ok) {
            return false;
        }
        uint8_t *      R     = (uint8_t *) ccb_rx_bi.host_address;
        const unsigned ralign = si_rx.command_alignment != 0 ? si_rx.command_alignment : 256u;
        // scal_stream_submit takes the stream's SUBMISSION alignment and rejects a
        // pi that is not a multiple of it (scal_rt_gaudi2.cpp:134), while the ring
        // itself pads to the COMMAND alignment. Conflating the two is what made the
        // first rx submit return SCAL_INVALID_PARAM.
        const unsigned rsub = si_rx.submission_alignment != 0 ? si_rx.submission_alignment : 1u;
        unsigned &     off_r = rx_off;
        size_t         o = 0;
        while (o < bytes) {
            const uint32_t n = (uint32_t) std::min<size_t>(STAGE_BYTES, bytes - o);
            auto place = [&]() {
                if ((off_r % ralign) + psz <= ralign) {
                    return;
                }
                const unsigned rem = ralign - (off_r % ralign);
                memset(R + off_r, 0, rem);
                if (rem >= 4) {
                    const uint32_t nop = sched_nop_word((rem - 4) / 4);
                    memcpy(R + off_r, &nop, 4);
                }
                off_r += rem;
            };
            place();
            h295_pdma_pkt * t = (h295_pdma_pkt *) (R + off_r);
            memset(t, 0, psz);
            t->d0            = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_RX << 5);
            t->d1            = 1u << 18;  // batch_count = 1
            t->src_addr      = src_va + o;
            t->dst_addr      = stage_bi.device_address;
            t->transfer_size = n;
            off_r += psz;
            place();
            h295_pdma_pkt * b = (h295_pdma_pkt *) (R + off_r);
            memset(b, 0, psz);
            b->d0       = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_RX << 5) | (1u << 10);
            b->d1       = 1u << 18;
            b->pay_addr = cgi_rx.index_in_scheduler;
            off_r += psz;

            const int rc = stream_submit(st_rx, off_r, rsub);
            ++rx_target;
            const int w = (rc == 0) ? cg_wait(cg_rx, rx_target, 5000000) : -99;
            printf("[MCARR] rx %-7s dst=0x%llx+0x%05zx len=%u submit=%d wait=%d pi=%u\n", tag,
                   (unsigned long long) src_va, o, n, rc, w, off_r);
            if (rc != 0 || w != 0) {
                return false;
            }
            memcpy(dst + o, S, n);
            o += n;
        }
        return true;
    };
    // h627.21: the RX d2h above has an unproven engine-group encoding -- it is the
    // ONLY place in the tree that submits SCHED_GROUP_PDMA_RX, both of adopt8's
    // and adopt9's copies timed out or returned the stage's stale contents, and
    // the fixture that retires reads C with HL_DEBUG_OP_READBLOCK instead
    // (h495_sob_probe.c, the C verdict). Default is therefore the probe's own
    // read; GAUDI_MCARR_READBACK=pdma keeps the stream copy for the experiment
    // that will fix it.
    const char * rb_mode = getenv("GAUDI_MCARR_READBACK");
    const bool   rb_debug = rb_mode != nullptr && strcmp(rb_mode, "debug") == 0;
    const bool   rb_pdma  = rb_mode != nullptr && strcmp(rb_mode, "pdma") == 0;
    auto readback = [&](uint64_t va, uint8_t * dst, size_t bytes, const char * tag) -> bool {
        if (!rb_debug && !rb_pdma && rx_ok) {
            return rx_d2h(va, dst, bytes, tag);
        }
        if (rb_pdma) {
            return d2h(va, dst, bytes, tag);
        }
        size_t o = 0;
        while (o < bytes) {
            // 4 KiB, not the ioctl's 16 KiB cap: the KMD translates the block's
            // FIRST dword and then reads size/4 consecutive dwords from
            // phys+i*4 (common/device.c), so a block is only sound while it stays
            // inside one physically contiguous run. The probe reads C in 4096-B
            // steps (h495_sob_probe.c); at 16 KiB this read dies at +0x1c000.
            const uint32_t n = (uint32_t) std::min<size_t>(0x1000u, bytes - o);
            if (!gaudi_cfg_read_block(fd, va + o, dst + o, n)) {
                printf("[MCARR FAIL] %s HL_DEBUG_OP_READBLOCK at +0x%zx (no verdict on C)\n", tag, o);
                return false;
            }
            o += n;
        }
        printf("[MCARR] readback %-7s %zu B by HL_DEBUG_OP_READBLOCK (the probe's own path)\n", tag,
               bytes);
        return true;
    };
    {
        if (!readback(c_va, (uint8_t *) got.data(), c_bytes, "C-out")) {
            return finish(1);
        }
    }
    size_t sentinel = 0, nan_out = 0, exact = 0, wrong = 0;
    double se = 0.0, ss = 0.0, max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < c_elems; ++i) {
        if (got[i] == 0x7E00u) {
            ++sentinel;
        }
        const float g = ggml_fp16_to_fp32(got[i]);
        const float r = ref[i];
        if (std::isnan(g)) {
            ++nan_out;
        }
        if (got[i] == ggml_fp32_to_fp16(r)) {
            ++exact;
        } else if (!std::isnan(g)) {
            ++wrong;
        }
        const double d = (double) g - (double) r;
        se += d * d;
        ss += (double) r * (double) r;
        max_abs = std::max(max_abs, std::fabs((double) d));
        max_ref = std::max(max_ref, std::fabs((double) r));
    }
    const size_t   covered = c_elems - sentinel;
    const double   nmse    = ss > 0.0 ? se / ss : (se == 0.0 ? 0.0 : -1.0);
    const double   gflop   = 2.0 * (double) M * (double) N * (double) K * 1e-9;
    const double   tflops  = wall > 0 ? gflop / ((double) wall * 1e-6) : 0.0;
    printf("[MCARR] C %zu/%zu stored (%.2f%%), NaN %zu, exact %zu, wrong %zu\n", covered, c_elems,
           100.0 * (double) covered / (double) c_elems, nan_out, exact, wrong);
    printf("[MCARR] NMSE %.6e max_abs %.6g max_ref %.6g | wall %llu us engine-only, %.1f GFLOP -> %.1f TFLOPS\n",
           nmse, max_abs, max_ref, wall, gflop, tflops);

    // h627.20: the two diagnostics that separate "the engine wrote nothing" from
    // "the copy is a no-op".
    //   1. how much of C is still exactly the input we published (an untouched C
    //      means the engine's stores did not land in this buffer);
    //   2. a d2h of A, which no engine writes -- it must round-trip a16 exactly,
    //      or the read path is what the C verdict is measuring.
    {
        size_t c_in_hits = 0;
        for (size_t i = 0; i < c_elems; ++i) {
            c_in_hits += (got[i] == c16[i]) ? 1u : 0u;
        }
        printf("[MCARR] C == C-in for %zu/%zu elements (%.2f%%)\n", c_in_hits, c_elems,
               100.0 * (double) c_in_hits / (double) c_elems);
        bool a_ok = readback(a_va, a_back.data(), a_bytes, "A-ctrl");
        size_t a_hits = 0;
        if (a_ok) {
            for (size_t i = 0; i < a_bytes; ++i) {
                a_hits += (a_back[i] == ((const uint8_t *) a16.data())[i]) ? 1u : 0u;
            }
        }
        // Advisory only. A 256 KiB block read of A stops at +0xf000 on this card
        // (READBLOCK translates one dword per request and sweeps the rest), so an
        // A control that fails to READ says nothing about C -- both buffers are
        // read the same way and C's verdict is the one that carries a number.
        printf("[MCARR] A round-trip: %zu/%zu B equal to what was published -> %s\n", a_hits, a_bytes,
               !a_ok ? "inconclusive (the 256 KiB A read hit READBLOCK's page limit)"
                     : (a_hits == a_bytes ? "the d2h path is sound"
                                          : "A did not round-trip"));
    }

    const bool pass = lrc == 0 && lw == 0 && covered > 0 && (ss == 0.0 || nmse <= 1e-4);
    printf("[MCARR %s] coverage %zu/%zu wrong %zu nmse %.3e wall %llu us cg_wait %d\n",
           pass ? "PASS" : "FAIL", covered, c_elems, wrong, nmse, wall, lw);
    return finish(pass ? 0 : 1);
}

// h628 item 0 — the ONE assumption the MME port rests on: can a libscal-owned
// stream PDMA-publish into an *hlthunk* allocation rather than a scal pool
// buffer?
//
// The carrier that computes (§11.122) has always staged its operands into
// scal's own `hbm_shared` pool. The backend's operands are hlthunk allocations
// — `hlthunk_device_memory_alloc` + `hlthunk_device_memory_map` on the
// launcher's fd, the identical pair `launcher::scratch()` (a launcher-owned
// buffer, gaudi-launch-hlthunk.cpp scratch_keyed) and the backend's ggml
// buffer (ggml-gaudi.cpp:449-456) both use. If scal's PDMA engine cannot
// address that buffer class, the port changes shape: the backend would have to
// route GEMM operands through scal pools — a memory-architecture change, not a
// transport swap.
//
// This rung is that falsifier and NOTHING else: no MME, no ECB list, no
// launch. It scal_inits on the fd the launcher owns, allocates ONE buffer
// through the launcher's own allocator, PDMA-publishes a known pattern into it
// on scal's compute0 stream, waits ONE completion credit, PDMA d2h's it back on
// scal's own `pdma_rx0` stream, and compares byte-for-byte. PASS = the
// allocation class is usable; a fault or a timeout stops the port cold.
int rung_mme_scal_hlthunk_probe() {
    using namespace ggml::gaudi;

    constexpr size_t   STAGE_CAP     = 8u << 20;   // one PDMA chunk ceiling
    constexpr uint32_t CCB_BYTES     = 0x10000u;   // compute0 / pdma_rx ring floor
    constexpr uint32_t DEFAULT_BYTES = 1u << 20;   // the pattern by default

    if (on_stub()) {
        printf("[H628] card-only rung: the stub has no scal runtime and no PDMA\n");
        return 1;
    }

    // ---- 0. the scal runtime (scal.h is not installed; ABI as h295/raw_mme) --
    dlopen("libhl_logger.so", RTLD_NOW | RTLD_GLOBAL);
    void * hscal = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (hscal == nullptr) {
        printf("[H628 FAIL] libscal.so not loadable (%s) — no submit made\n", dlerror());
        return 1;
    }
    using scal_init_fn       = int (*)(int, const char *, void **, void *);
    using scal_destroy_fn    = int (*)(void *);
    using scal_get_pool_fn   = int (*)(void *, const char *, void **);
    using scal_alloc_fn      = int (*)(void *, uint64_t, void **);
    using scal_info_fn       = int (*)(void *, void *);
    using scal_get_stream_fn = int (*)(void *, const char *, void **);
    using scal_prio_fn       = int (*)(void *, unsigned);
    using scal_setbuf_fn     = int (*)(void *, void *);
    using scal_sinfo_fn      = int (*)(void *, h295_scal_stream_info *);
    using scal_get_cg_fn     = int (*)(void *, const char *, void **);
    using scal_cginfo_fn     = int (*)(void *, h295_scal_cg_info *);
    using scal_submit_fn     = int (*)(void *, unsigned, unsigned);
    using scal_cgwait_fn     = int (*)(void *, uint64_t, uint64_t);
    auto scal_init     = (scal_init_fn) dlsym(hscal, "scal_init");
    auto scal_destroy  = (scal_destroy_fn) dlsym(hscal, "scal_destroy");
    auto get_pool      = (scal_get_pool_fn) dlsym(hscal, "scal_get_pool_handle_by_name");
    auto alloc_buf     = (scal_alloc_fn) dlsym(hscal, "scal_allocate_buffer");
    auto buf_info      = (scal_info_fn) dlsym(hscal, "scal_buffer_get_info");
    auto get_stream    = (scal_get_stream_fn) dlsym(hscal, "scal_get_stream_handle_by_name");
    auto stream_prio   = (scal_prio_fn) dlsym(hscal, "scal_stream_set_priority");
    auto stream_setbuf = (scal_setbuf_fn) dlsym(hscal, "scal_stream_set_commands_buffer");
    auto stream_info   = (scal_sinfo_fn) dlsym(hscal, "scal_stream_get_info");
    auto get_cg        = (scal_get_cg_fn) dlsym(hscal, "scal_get_completion_group_handle_by_name");
    auto cg_info       = (scal_cginfo_fn) dlsym(hscal, "scal_completion_group_get_info");
    auto stream_submit = (scal_submit_fn) dlsym(hscal, "scal_stream_submit");
    auto cg_wait       = (scal_cgwait_fn) dlsym(hscal, "scal_completion_group_wait");
    if (!scal_init || !scal_destroy || !get_pool || !alloc_buf || !buf_info || !get_stream ||
        !stream_prio || !stream_setbuf || !stream_info || !get_cg || !cg_info || !stream_submit || !cg_wait) {
        printf("[H628 FAIL] libscal.so lacks the init/stream/cg symbols — no submit made\n");
        return 1;
    }

    // ---- 1. one fd, shared by the launcher and scal -------------------------
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[H628 FAIL] no device — no submit made\n");
        return 1;
    }
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[H628 FAIL] debug mode — no submit made\n");
        hlthunk_close(fd);
        return 1;
    }
    hlthunk_session & sess = gaudi_session_for_fd(fd);  // the fd the launcher will own
    if (!sess.ok()) {
        printf("[H628 FAIL] session attach on fd=%d — no submit made\n", fd);
        hlthunk_close(fd);
        return 1;
    }

    std::unique_ptr<launcher> l;
    void *                    sh = nullptr;
    uint64_t                  probe_handle = 0, probe_va = 0;
    auto finish = [&](int rc) {
        // h627.25: the fixture that leaves the card clean sleeps one second
        // before its teardown; make that window one variable here too.
        const uint32_t settle_ms = env_u32("GAUDI_H628_SETTLE_MS", 0);
        if (settle_ms != 0) {
            printf("[H628] settle %u ms before teardown\n", settle_ms);
            fflush(stdout);
            usleep((useconds_t) settle_ms * 1000u);
        }
        if (probe_handle != 0) {  // GAUDI_H628_ALLOC=buffer owns its allocation
            hlthunk_memory_unmap(fd, probe_va);
            hlthunk_device_memory_free(fd, probe_handle);
            probe_handle = 0;
        }
        l.reset();  // frees the launcher-owned buffer while the fd is still open
        if (sh != nullptr) {
            if (env_u32("GAUDI_H628_NODESTROY", 0) == 0) {
                scal_destroy(sh);
            } else {
                printf("[H628] scal_destroy SKIPPED (GAUDI_H628_NODESTROY=1)\n");
            }
            sh = nullptr;
        }
        hlthunk_close(fd);
        return rc;
    };

    // ---- 2. the operand-class buffer + the scal runtime, in either order -----
    // Two knobs make the isolation matrix one build:
    //   GAUDI_H628_ALLOC=scratch (default) | buffer
    //     scratch: `launcher::scratch` -> `scratch_keyed` -> hlthunk alloc+map
    //              (gaudi-launch-hlthunk.cpp:1853-1862). Needs the launcher.
    //     buffer:  the call site the backend's GEMM-operand tensors use,
    //              ggml_backend_gaudi_buffer_type_impl::alloc_buffer
    //              (ggml-gaudi.cpp:439-456): the SAME hlthunk alloc+map pair
    //              with the size GGML_PAD'd to 256. That impl opens its own
    //              device fd (one hlthunk_open per device per process), so it
    //              cannot share this rung's fd; this reproduces its exact call
    //              on the same fd. It does NOT need the launcher.
    //   GAUDI_H628_ORDER=allocfirst (default) | scalinitfirst
    //     allocfirst: allocate BEFORE scal_init -- the backend's real order
    //                 (operands at model load, scal on the first dispatch).
    //     scalinitfirst: scal_init first, then allocate (the plan's wording).
    const size_t want_bytes = (size_t) std::min<uint32_t>(
        std::max<uint32_t>(env_u32("GAUDI_H628_BYTES", DEFAULT_BYTES), 4096u), (uint32_t) STAGE_CAP);
    const size_t buf_bytes  = (want_bytes + 4095u) & ~(size_t) 4095u;
    const char * alloc_mode = getenv("GAUDI_H628_ALLOC");
    const bool   use_buft   = alloc_mode != nullptr && strcmp(alloc_mode, "buffer") == 0;
    const char * order_s    = getenv("GAUDI_H628_ORDER");
    const bool   scal_first = order_s != nullptr && strcmp(order_s, "scalinitfirst") == 0;
    constexpr size_t BUFT_ALIGN = 256;  // GGML_GAUDI_BUFFER_ALIGNMENT (ggml-gaudi.cpp:106)

    auto alloc_probe = [&]() -> bool {
        if (use_buft) {
            const size_t padded = GGML_PAD(buf_bytes, BUFT_ALIGN);
            probe_handle = hlthunk_device_memory_alloc(fd, padded, /*page_size*/ 0, /*contiguous*/ true,
                                                       /*shared*/ false);
            probe_va     = probe_handle != 0 ? hlthunk_device_memory_map(fd, probe_handle, 0) : 0;
            printf("[H628] probe buffer %zu B (GGML_PAD->%zu) via alloc_buffer shape "
                   "(hlthunk alloc+map) VA 0x%llx\n", buf_bytes, padded, (unsigned long long) probe_va);
        } else {
            l.reset(create_hlthunk_launcher(fd));
            if (!l || l->device_fd() != fd) {
                printf("[H628 FAIL] hlthunk launcher on fd=%d — no submit made\n", fd);
                return false;
            }
            probe_va = l->scratch(buf_bytes);
            printf("[H628] probe buffer %zu B via launcher::scratch (hlthunk alloc+map) VA 0x%llx\n",
                   buf_bytes, (unsigned long long) probe_va);
        }
        if (probe_va == 0) {
            printf("[H628 FAIL] %s returned VA 0 for %zu B\n",
                   use_buft ? "alloc_buffer shape" : "launcher::scratch", buf_bytes);
            return false;
        }
        return true;
    };

    // ---- 3. scal up on the fd, and the operand buffer in the chosen order ---
    if (!scal_first) {
        if (!alloc_probe()) {
            printf("[H628 FAIL] pre-scal alloc — no submit made\n");
            return finish(1);
        }
    }
    const int init_rc = scal_init(fd, ":/default.json", &sh, nullptr);
    printf("[H628] scal_init rc=%d on fd=%d order=%s alloc=%s\n", init_rc, fd,
           scal_first ? "scalinitfirst" : "allocfirst", use_buft ? "buffer" : "scratch");
    if (init_rc != 0) {
        printf("[H628 FAIL] scal_init refused — no submit made\n");
        return finish(1);
    }
    if (scal_first) {
        if (!alloc_probe()) {
            printf("[H628 FAIL] post-scal alloc — no submit made\n");
            return finish(1);
        }
    }
    // NB: no ARC0 DCCM block read anywhere in this run — it is what reset the
    // card in every h627 arm that made it (§11.139).
    // 3b. DIAGNOSTIC: a plain hlthunk alloc AFTER scal_init, so the mechanism is
    // named rather than inferred. The first build (scal then scratch) got VA 0
    // here; the reordered build (launcher+scratch, then scal) got scal_init -5.
    {
        uint64_t dh = hlthunk_device_memory_alloc(fd, 1u << 20, 0, /*contiguous*/ true, /*shared*/ false);
        uint64_t dv = dh != 0 ? hlthunk_device_memory_map(fd, dh, 0) : 0;
        printf("[H628] after-scal_init raw hlthunk alloc (1 MiB): %s (VA 0x%llx)\n",
               dv != 0 ? "OK" : "FAILED", (unsigned long long) dv);
        if (dv != 0) {
            hlthunk_memory_unmap(fd, dv);
            hlthunk_device_memory_free(fd, dh);
        }
    }

    // ---- 4. host buffers + the two streams from scal's pools ----------------
    struct scal_buffer_info {
        void *   pool;
        uint32_t core_address;
        void *   host_address;
        uint64_t device_address;
    };
    void *           hp = nullptr;
    void *           ccb = nullptr, * ccb_rx = nullptr, * stage_tx = nullptr, * stage_rx = nullptr;
    scal_buffer_info ccb_bi{}, ccb_rx_bi{}, tx_bi{}, rx_bi{};
    const bool pools_ok = get_pool(sh, "host_shared", &hp) == 0 && hp != nullptr;
    const bool alloc_ok = pools_ok && alloc_buf(hp, CCB_BYTES, &ccb) == 0 && ccb != nullptr &&
                          alloc_buf(hp, CCB_BYTES, &ccb_rx) == 0 && ccb_rx != nullptr &&
                          alloc_buf(hp, buf_bytes, &stage_tx) == 0 && stage_tx != nullptr &&
                          alloc_buf(hp, buf_bytes, &stage_rx) == 0 && stage_rx != nullptr &&
                          buf_info(ccb, &ccb_bi) == 0 && buf_info(ccb_rx, &ccb_rx_bi) == 0 &&
                          buf_info(stage_tx, &tx_bi) == 0 && buf_info(stage_rx, &rx_bi) == 0 &&
                          ccb_bi.host_address != nullptr && ccb_rx_bi.host_address != nullptr &&
                          tx_bi.host_address != nullptr && tx_bi.device_address != 0 &&
                          rx_bi.host_address != nullptr && rx_bi.device_address != 0;
    if (!alloc_ok) {
        printf("[H628 FAIL] scal host_shared pool/buffers (pool %p) — no submit made\n", hp);
        return finish(1);
    }
    printf("[H628] host_shared: ccb 0x%08x | stage_tx dev 0x%llx host %p | stage_rx dev 0x%llx host %p\n",
           ccb_bi.core_address, (unsigned long long) tx_bi.device_address, tx_bi.host_address,
           (unsigned long long) rx_bi.device_address, rx_bi.host_address);

    void *                cg = nullptr, * cg_rx = nullptr, * st = nullptr, * st_rx = nullptr;
    h295_scal_cg_info     cgi{};
    h295_scal_stream_info si{};
    const int cg_rc    = get_cg(sh, "compute_completion_queue0", &cg);
    const int cgi_rc   = (cg_rc == 0 && cg != nullptr) ? cg_info(cg, &cgi) : -1;
    const int st_rc    = get_stream(sh, "compute0", &st);
    const int prio_rc  = (st_rc == 0 && st != nullptr) ? stream_prio(st, 1 /* SCAL_HIGH_PRIORITY */) : -1;
    const int buf_rc   = (st_rc == 0 && st != nullptr) ? stream_setbuf(st, ccb) : -1;
    const int sinfo_rc = (buf_rc == 0) ? stream_info(st, &si) : -1;
    if (cg_rc != 0 || cg == nullptr || cgi_rc != 0 || st_rc != 0 || st == nullptr || buf_rc != 0 ||
        sinfo_rc != 0) {
        printf("[H628 FAIL] compute0 stream/cg (cg=%d cgi=%d st=%d prio=%d buf=%d info=%d) — no submit made\n",
               cg_rc, cgi_rc, st_rc, prio_rc, buf_rc, sinfo_rc);
        return finish(1);
    }

    // h627.22: the d2h is its OWN engine group (SCAL_PDMA_RX_GROUP = 6) with its
    // own stream + completion queue in the shipped config (`pdma_rx`).
    h295_scal_cg_info     cgi_rx{};
    h295_scal_stream_info si_rx{};
    const int rx_st_rc  = get_stream(sh, "pdma_rx0", &st_rx);
    const int rx_buf_rc = (rx_st_rc == 0 && st_rx != nullptr) ? stream_setbuf(st_rx, ccb_rx) : -1;
    const int rx_inf_rc = (rx_buf_rc == 0) ? stream_info(st_rx, &si_rx) : -1;
    const int rx_cg_rc  = get_cg(sh, "pdma_rx_completion_queue0", &cg_rx);
    const int rx_cgi_rc = (rx_cg_rc == 0 && cg_rx != nullptr) ? cg_info(cg_rx, &cgi_rx) : -1;
    if (rx_st_rc != 0 || st_rx == nullptr || rx_buf_rc != 0 || rx_inf_rc != 0 || rx_cg_rc != 0 ||
        cg_rx == nullptr || rx_cgi_rc != 0) {
        printf("[H628 FAIL] pdma_rx0 stream/cg (st=%d buf=%d info=%d cg=%d cgi=%d) — no submit made\n",
               rx_st_rc, rx_buf_rc, rx_inf_rc, rx_cg_rc, rx_cgi_rc);
        return finish(1);
    }
    memset(ccb_bi.host_address, 0, CCB_BYTES);
    memset(ccb_rx_bi.host_address, 0, CCB_BYTES);
    printf("[H628] compute0 cg idx %u (cur %llu, sub_align %u cmd_align %u) | "
           "pdma_rx0 cg idx %u (cur %llu, sub_align %u cmd_align %u)\n",
           cgi.index_in_scheduler, (unsigned long long) cgi.current_value, si.submission_alignment,
           si.command_alignment, cgi_rx.index_in_scheduler, (unsigned long long) cgi_rx.current_value,
           si_rx.submission_alignment, si_rx.command_alignment);

    // ---- 5. a known pattern, published by PDMA_TX into the hlthunk buffer ---
    const size_t         n = buf_bytes;
    std::vector<uint8_t> want(n), got(n, 0xA5);
    static const char    magic[8] = { 'H', '6', '2', '8', 'P', 'D', 'M', 'A' };
    memcpy(want.data(), magic, sizeof(magic));
    for (size_t i = sizeof(magic); i < n; ++i) {
        want[i] = (uint8_t) ((i * 131u + 0x5Au) ^ (i >> 8));
    }
    memcpy(tx_bi.host_address, want.data(), n);  // the PDMA source (host_shared)
    memset(rx_bi.host_address, 0xA5, n);         // the d2h destination: distinct, non-matching

    const unsigned align = si.command_alignment ? si.command_alignment : 256u;
    const unsigned psz   = (unsigned) sizeof(h295_pdma_pkt);

    // Place one [transfer, signal_to_cg] pair at the running offset, padding
    // only where a packet would straddle a command-alignment window (the
    // fixture's `ring_place`, §11.122).
    auto emit = [&](uint8_t * ring, unsigned & o, unsigned cmd_align, uint32_t group, uint64_t src,
                    uint64_t dst, uint32_t len, unsigned signal_idx) {
        auto place = [&]() {
            if ((o % cmd_align) + psz <= cmd_align) {
                return;
            }
            const unsigned rem = cmd_align - (o % cmd_align);
            memset(ring + o, 0, rem);
            if (rem >= 4) {
                const uint32_t nop = sched_nop_word((rem - 4) / 4);
                memcpy(ring + o, &nop, 4);
            }
            o += rem;
        };
        place();
        h295_pdma_pkt * t = (h295_pdma_pkt *) (ring + o);
        memset(t, 0, psz);
        t->d0            = SCHED_CMD_PDMA_BATCH_TRANSFER | (group << 5);
        t->d1            = 1u << 18;  // batch_count = 1
        t->src_addr      = src;
        t->dst_addr      = dst;
        t->transfer_size = len;
        o += psz;
        place();
        h295_pdma_pkt * b = (h295_pdma_pkt *) (ring + o);
        memset(b, 0, psz);
        b->d0       = SCHED_CMD_PDMA_BATCH_TRANSFER | (group << 5) | (1u << 10);  // signal_to_cg
        b->d1       = 1u << 18;
        b->pay_addr = signal_idx;
        o += psz;
    };

    // TX: host_shared stage -> the hlthunk buffer, one submit, ONE credit.
    uint8_t * P     = (uint8_t *) ccb_bi.host_address;
    unsigned  p_off = 0;
    emit(P, p_off, align, SCHED_GROUP_PDMA_TX_DATA, tx_bi.device_address, probe_va, (uint32_t) n,
         cgi.index_in_scheduler);
    const int tx_rc = stream_submit(st, p_off, si.submission_alignment);
    const int tx_w  = (tx_rc == 0) ? cg_wait(cg, cgi.current_value + 1, 5000000) : -99;
    printf("[H628] PDMA_TX %zu B -> VA 0x%llx on compute0: submit=%d wait=%d pi=%u (ONE credit)\n", n,
           (unsigned long long) probe_va, tx_rc, tx_w, p_off);
    if (tx_rc != 0 || tx_w != 0) {
        printf("[H628 FAIL] PDMA_TX did not complete — no d2h\n");
        return finish(1);
    }

    // RX: the hlthunk buffer -> host_shared stage, on scal's own pdma_rx0 stream.
    uint8_t *      R     = (uint8_t *) ccb_rx_bi.host_address;
    const unsigned ralign = si_rx.command_alignment ? si_rx.command_alignment : 256u;
    const unsigned rsub   = si_rx.submission_alignment ? si_rx.submission_alignment : 1u;
    unsigned        r_off = 0;
    emit(R, r_off, ralign, SCHED_GROUP_PDMA_RX, probe_va, rx_bi.device_address, (uint32_t) n,
         cgi_rx.index_in_scheduler);
    const int rx_rc = stream_submit(st_rx, r_off, rsub);
    const int rx_w  = (rx_rc == 0) ? cg_wait(cg_rx, cgi_rx.current_value + 1, 5000000) : -99;
    printf("[H628] PDMA_RX %zu B <- VA 0x%llx on pdma_rx0: submit=%d wait=%d pi=%u (ONE credit)\n", n,
           (unsigned long long) probe_va, rx_rc, rx_w, r_off);
    if (rx_rc != 0 || rx_w != 0) {
        printf("[H628 FAIL] PDMA_RX did not complete\n");
        return finish(1);
    }
    memcpy(got.data(), rx_bi.host_address, n);

    // ---- 6. byte-for-byte -----------------------------------------------------
    size_t diff = 0, first = n;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != want[i]) {
            if (first == n) {
                first = i;
            }
            ++diff;
        }
    }
    const bool pass = diff == 0;
    printf("[H628] round-trip: %zu/%zu B match", n - diff, n);
    if (!pass) {
        printf(" (first diff @ %zu: got 0x%02x want 0x%02x)", first, got[first], want[first]);
    }
    printf("\n");
    printf("[H628 %s] an hlthunk allocation %s a scal PDMA_TX/PDMA_RX round trip"
           " -> the backend-operand class is %s\n",
           pass ? "PASS" : "FAIL", pass ? "survives" : "does NOT survive",
           pass ? "publishable from a scal-owned stream" : "NOT publishable from a scal-owned stream");
    return finish(pass ? 0 : 1);
}


// ── h637: the scal-owned operand arena's two gates ──────────────────────────
//
// h628 item 0 forced the arena's shape: the carrier's operands must be
// scal-pool memory allocated AFTER scal_init (region 5, `hbm_shared`, the only
// engine-addressable HBM window). The port therefore needs a resident operand
// plane filled by copies. Two numbers decide whether such a plane can exist:
//
//   1. the pool ceiling -- h639's routed set is 47.72 GiB in f16;
//   2. the fill rate    -- h642's break-even is 468 GB/s of D2D into the pool.
//
// Model-free. One process per arm (GAUDI_H637_ARM), so a fault in one arm
// cannot take the others with it. No ARC0 DCCM block read anywhere.
//
//   ceiling  allocate upward from hbm_shared and global_hbm, freeing between:
//            64/128/200/256 MiB, 1/4/8/16/32/48 GiB. Records the largest single
//            allocation that succeeds and the failure rc beyond it. DECIDING.
//   fill     time copies into a scal-pool buffer, PDMA first (the proven h627
//            path) then the D2D form. Cells: 4 MiB x1, 64 MiB x1, 64 MiB x16
//            (= 1 GiB of traffic; a 1 GiB *buffer* cannot exist in a 256 MB
//            pool). This arm is PDMA only, so it cannot be a stray fault.
//   edma     the EDMA cells alone (SCHED_GROUP_EDMA_COMPUTE, the only D2D
//            engine), run as its own process after `fill` proves PDMA.
//
// Gaudi2 EDMA is reliable at 4 channels (qids 8/12/48/52); 5+ time out. The
// scal scheduler routes one dispatch to EDMA_COMPUTE_GROUP; the 4-channel
// spread is the raw-QMAN `pdma_bw` rung's (measured 619.7 GB/s D2D).
int rung_h637_scal_arena() {
    using namespace ggml::gaudi;
    constexpr uint32_t CCB_BYTES  = 0x10000u;  // scal stream ring floor
    constexpr size_t   CHUNK      = 8u << 20;  // one PDMA transfer (h627)
    constexpr uint64_t MiB        = 1ull << 20;
    constexpr uint64_t GiB        = 1ull << 30;
    constexpr double   NEEDED_GIB = 47.72;     // h639 routed f16 plane

    if (on_stub()) {
        printf("[H637] card-only rung: the stub has no scal runtime and no DMA\n");
        return 1;
    }
    const char * arm_s = getenv("GAUDI_H637_ARM");
    if (arm_s == nullptr || arm_s[0] == '\0') {
        arm_s = "ceiling";
    }

    // ---- 0. the scal runtime (ABI declared; scal.h is not installed) --------
    dlopen("libhl_logger.so", RTLD_NOW | RTLD_GLOBAL);
    void * hscal = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (hscal == nullptr) {
        printf("[H637 FAIL] libscal.so not loadable (%s) — no submit made\n", dlerror());
        return 1;
    }
    using scal_init_fn       = int (*)(int, const char *, void **, void *);
    using scal_destroy_fn    = int (*)(void *);
    using scal_get_pool_fn   = int (*)(void *, const char *, void **);
    using scal_alloc_fn      = int (*)(void *, uint64_t, void **);
    using scal_free_fn       = int (*)(void *);
    using scal_info_fn       = int (*)(void *, void *);
    using scal_get_stream_fn = int (*)(void *, const char *, void **);
    using scal_prio_fn       = int (*)(void *, unsigned);
    using scal_setbuf_fn     = int (*)(void *, void *);
    using scal_sinfo_fn      = int (*)(void *, h295_scal_stream_info *);
    using scal_get_cg_fn     = int (*)(void *, const char *, void **);
    using scal_cginfo_fn     = int (*)(void *, h295_scal_cg_info *);
    using scal_submit_fn     = int (*)(void *, unsigned, unsigned);
    using scal_cgwait_fn     = int (*)(void *, uint64_t, uint64_t);
    auto scal_init     = (scal_init_fn) dlsym(hscal, "scal_init");
    auto scal_destroy  = (scal_destroy_fn) dlsym(hscal, "scal_destroy");
    auto get_pool      = (scal_get_pool_fn) dlsym(hscal, "scal_get_pool_handle_by_name");
    auto alloc_buf     = (scal_alloc_fn) dlsym(hscal, "scal_allocate_buffer");
    auto free_buf      = (scal_free_fn) dlsym(hscal, "scal_free_buffer");
    auto buf_info      = (scal_info_fn) dlsym(hscal, "scal_buffer_get_info");
    auto get_stream    = (scal_get_stream_fn) dlsym(hscal, "scal_get_stream_handle_by_name");
    auto stream_prio   = (scal_prio_fn) dlsym(hscal, "scal_stream_set_priority");
    auto stream_setbuf = (scal_setbuf_fn) dlsym(hscal, "scal_stream_set_commands_buffer");
    auto stream_info   = (scal_sinfo_fn) dlsym(hscal, "scal_stream_get_info");
    auto get_cg        = (scal_get_cg_fn) dlsym(hscal, "scal_get_completion_group_handle_by_name");
    auto cg_info       = (scal_cginfo_fn) dlsym(hscal, "scal_completion_group_get_info");
    auto stream_submit = (scal_submit_fn) dlsym(hscal, "scal_stream_submit");
    auto cg_wait       = (scal_cgwait_fn) dlsym(hscal, "scal_completion_group_wait");
    if (!scal_init || !scal_destroy || !get_pool || !alloc_buf || !free_buf || !buf_info ||
        !get_stream || !stream_prio || !stream_setbuf || !stream_info || !get_cg || !cg_info ||
        !stream_submit || !cg_wait) {
        printf("[H637 FAIL] libscal.so lacks the init/stream/cg/free symbols — no submit made\n");
        return 1;
    }

    // ---- 1. device + debug mode; scal_init BEFORE any device allocation -----
    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[H637 FAIL] no device — no submit made\n");
        return 1;
    }
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[H637 FAIL] debug mode — no submit made\n");
        hlthunk_close(fd);
        return 1;
    }
    // h647 rawedma arm: the legacy direct-CS transport on this same fd, attached
    // BEFORE scal_init (h628: session attach + scal_init on one fd, in this order,
    // is the proven pair). Every other arm is untouched.
    const bool        raw_arm = strcmp(arm_s, "rawedma") == 0;
    hlthunk_session * rq      = nullptr;
    if (raw_arm) {
        setenv("GAUDI_SUBMIT", "legacy", 1);
        rq = &gaudi_session_for_fd(fd);
        if (!rq->ok()) {
            printf("[H637 FAIL] hlthunk session attach (rawedma) — no submit made\n");
            hlthunk_close(fd);
            return 1;
        }
    }
    void * sh = nullptr;
    auto   finish = [&](int rc) {
        if (sh != nullptr) {
            const uint32_t settle_ms = env_u32("GAUDI_H637_SETTLE_MS", 0);
            if (settle_ms != 0) {
                printf("[H637] settle %u ms before teardown\n", settle_ms);
                fflush(stdout);
                usleep((useconds_t) settle_ms * 1000u);
            }
            scal_destroy(sh);
            sh = nullptr;
        }
        hlthunk_close(fd);
        return rc;
    };

    // The probe script exports SCAL_CFG_OVERRIDE_PATH; the rung reports the
    // resulting scal_init rc rather than reading that library env var itself.
    const int init_rc = scal_init(fd, ":/default.json", &sh, nullptr);
    printf("[H637] arm=%s scal_init rc=%d\n", arm_s, init_rc);
    if (init_rc != 0) {
        printf("[H637 FAIL] scal_init refused under this pool config — no submit made\n");
        return finish(1);
    }
    // no ARC0 DCCM block read anywhere (§11.139) — the only reset cause here.

    struct scal_buffer_info {
        void *   pool;
        uint32_t core_address;
        void *   host_address;
        uint64_t device_address;
    };
    void * hp = nullptr, * dp = nullptr, * gp = nullptr;
    const int hprc = get_pool(sh, "host_shared", &hp);
    const int dprc = get_pool(sh, "hbm_shared", &dp);
    const int gprc = get_pool(sh, "global_hbm", &gp);
    printf("[H637] pools: host_shared=%p(rc %d) hbm_shared=%p(rc %d) global_hbm=%p(rc %d)\n", hp, hprc,
           dp, dprc, gp, gprc);

    // ---- 2. the ceiling ladder ---------------------------------------------
    auto ladder = [&](void * pool, const char * name) -> uint64_t {
        if (pool == nullptr) {
            printf("[H637] %-12s pool handle NULL — skipped\n", name);
            return 0;
        }
        const uint64_t sizes[] = { 64 * MiB,  128 * MiB, 200 * MiB, 256 * MiB, GiB,
                                   4 * GiB,   8 * GiB,   16 * GiB,  32 * GiB,  48 * GiB };
        uint64_t       best    = 0;
        for (uint64_t s : sizes) {
            void *       b  = nullptr;
            const auto   t0 = std::chrono::steady_clock::now();
            const int    rc = alloc_buf(pool, s, &b);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            if (rc == 0 && b != nullptr) {
                scal_buffer_info bi{};
                const int        ir = buf_info(b, &bi);
                printf("[H637] %-12s %8.1f MiB alloc OK   rc=%d dev=0x%llx core=0x%08x info=%d "
                       "wall=%.3f ms\n", name, (double) s / (double) MiB, rc,
                       (unsigned long long) bi.device_address, bi.core_address, ir, ms);
                free_buf(b);
                best = s;
            } else {
                printf("[H637] %-12s %8.1f MiB alloc FAIL rc=%d buf=%p wall=%.3f ms\n", name,
                       (double) s / (double) MiB, rc, b, ms);
            }
            fflush(stdout);
        }
        printf("[H637] %-12s CEILING: largest single allocation = %.3f GiB (%.1f MiB)\n", name,
               (double) best / (double) GiB, (double) best / (double) MiB);
        return best;
    };

    if (strcmp(arm_s, "ceiling") == 0) {
        printf("[H637] needed for the routed f16 plane: %.2f GiB (h639)\n", NEEDED_GIB);
        const uint64_t hbm_best = ladder(dp, "hbm_shared");
        const uint64_t glb_best = ladder(gp, "global_hbm");
        const bool     pass     = (double) hbm_best >= NEEDED_GIB * (double) GiB;
        printf("[H637] hbm_shared is the carrier-addressable pool (region 5); global_hbm is "
               "region 0 and NOT core-addressable.\n");
        printf("[H637 %s] CARRIER-ADDRESSABLE CEILING %.3f GiB vs needed %.2f GiB -> the "
               "resident operand plane %s fit.\n", pass ? "PASS" : "FAIL",
               (double) hbm_best / (double) GiB, NEEDED_GIB, pass ? "can" : "CANNOT");
        (void) glb_best;
        return finish(0);
    }

    // ---- 3. the fill arms: compute0 + cg, and the d2h verify stream --------
    void *                cg = nullptr, * st = nullptr, * cg_rx = nullptr, * st_rx = nullptr;
    h295_scal_cg_info     cgi{}, cgi_rx{};
    h295_scal_stream_info si{}, si_rx{};
    void *                ccb = nullptr, * ccb_rx = nullptr;
    scal_buffer_info      ccb_bi{}, ccb_rx_bi{};
    const bool streams_ok = (get_cg(sh, "compute_completion_queue0", &cg) == 0) && cg != nullptr &&
                            cg_info(cg, &cgi) == 0 && cgi.index_in_scheduler == 0 &&
                            (get_stream(sh, "compute0", &st) == 0) && st != nullptr &&
                            alloc_buf(hp, CCB_BYTES, &ccb) == 0 && ccb != nullptr &&
                            buf_info(ccb, &ccb_bi) == 0 && ccb_bi.host_address != nullptr &&
                            stream_setbuf(st, ccb) == 0 && stream_info(st, &si) == 0;
    const bool rx_ok = streams_ok && (get_stream(sh, "pdma_rx0", &st_rx) == 0) && st_rx != nullptr &&
                       alloc_buf(hp, CCB_BYTES, &ccb_rx) == 0 && ccb_rx != nullptr &&
                       buf_info(ccb_rx, &ccb_rx_bi) == 0 && ccb_rx_bi.host_address != nullptr &&
                       stream_setbuf(st_rx, ccb_rx) == 0 && stream_info(st_rx, &si_rx) == 0 &&
                       (get_cg(sh, "pdma_rx_completion_queue0", &cg_rx) == 0) && cg_rx != nullptr &&
                       cg_info(cg_rx, &cgi_rx) == 0;
    if (!streams_ok) {
        printf("[H637 FAIL] compute0 stream / completion group — no submit made\n");
        return finish(1);
    }
    memset(ccb_bi.host_address, 0, CCB_BYTES);
    if (rx_ok) {
        memset(ccb_rx_bi.host_address, 0, CCB_BYTES);
    }
    printf("[H637] compute0 cg idx %u cur %llu sub_align %u cmd_align %u | d2h %s\n",
           cgi.index_in_scheduler, (unsigned long long) cgi.current_value, si.submission_alignment,
           si.command_alignment, rx_ok ? "READY" : "unavailable");

    const unsigned align = si.command_alignment ? si.command_alignment : 256u;
    const unsigned psz   = (unsigned) sizeof(h295_pdma_pkt);
    uint8_t *      P     = (uint8_t *) ccb_bi.host_address;
    unsigned       off   = 0;  // monotone: the ring is published cumulatively (h627)

    auto place = [&](unsigned & o, unsigned cmd_align) {
        if ((o % cmd_align) + psz <= cmd_align) {
            return;
        }
        const unsigned rem = cmd_align - (o % cmd_align);
        memset(P + o, 0, rem);
        if (rem >= 4) {
            const uint32_t nop = sched_nop_word((rem - 4) / 4);
            memcpy(P + o, &nop, 4);
        }
        o += rem;
    };
    auto emit_transfer = [&](unsigned & o, uint32_t group, uint64_t src, uint64_t dst, uint32_t len) {
        place(o, align);
        h295_pdma_pkt * t = (h295_pdma_pkt *) (P + o);
        memset(t, 0, psz);
        t->d0            = SCHED_CMD_PDMA_BATCH_TRANSFER | (group << 5);
        t->d1            = 1u << 18;  // batch_count = 1
        t->src_addr      = src;
        t->dst_addr      = dst;
        t->transfer_size = len;
        o += psz;
    };
    auto emit_signal = [&](unsigned & o, uint32_t group, unsigned sig_idx) {
        place(o, align);
        h295_pdma_pkt * b = (h295_pdma_pkt *) (P + o);
        memset(b, 0, psz);
        b->d0       = SCHED_CMD_PDMA_BATCH_TRANSFER | (group << 5) | (1u << 10);  // signal_to_cg
        b->d1       = 1u << 18;
        b->pay_addr = sig_idx;
        o += psz;
    };

    // one completion credit per submit: the CG value advances by one per signal,
    // so each submit's target is the previous + 1 (h627: the credit count is not
    // stable across shapes, so track a monotone target across this process).
    uint64_t cg_target = cgi.current_value;
    // run one copy of `bytes`, `reps` times, in ONE submit followed by ONE
    // completion credit (h627: one credit per submit, launch included).
    auto run_copy = [&](uint32_t group, uint64_t src, uint64_t dst, size_t bytes, uint32_t reps,
                        const char * engine, const char * tag, uint32_t timeout_us) -> bool {
        cg_target += 1;
        const uint64_t target0 = cg_target;
        const unsigned start   = off;
        for (uint32_t r = 0; r < reps; ++r) {
            for (size_t o = 0; o < bytes; o += CHUNK) {
                const uint32_t n = (uint32_t) std::min<size_t>(CHUNK, bytes - o);
                emit_transfer(off, group, src + o, dst + o, n);
            }
        }
        emit_signal(off, group, cgi.index_in_scheduler);
        const auto  t0   = std::chrono::steady_clock::now();
        const int   rc   = stream_submit(st, off, si.submission_alignment);
        const int   w    = (rc == 0) ? cg_wait(cg, target0, timeout_us) : -99;
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double gbs  = (wall > 0.0) ? ((double) bytes * reps / wall) / 1e9 : 0.0;
        printf("[H637] %-9s %-16s %8.1f MiB x%-3u = %8.1f MiB | %7.1f GB/s | wall %8.3f ms | "
               "submit=%d wait=%d ring=%u.%u\n", engine, tag, (double) bytes / (double) MiB, reps,
               (double) bytes * reps / (double) MiB, gbs, wall * 1e3, rc, w, start, off);
        fflush(stdout);
        return rc == 0 && w == 0;
    };

    // d2h read-back of `bytes` from pool VA `va` into a host_shared buffer.
    void *           rxbuf = nullptr;
    scal_buffer_info rxbuf_bi{};
    const bool       rxbuf_ok = rx_ok && alloc_buf(hp, 0x10000u, &rxbuf) == 0 && rxbuf != nullptr &&
                                buf_info(rxbuf, &rxbuf_bi) == 0 && rxbuf_bi.host_address != nullptr &&
                                rxbuf_bi.device_address != 0;
    // h647: the d2h target is monotone across calls. It used to be the fresh
    // `current_value + 1` on every call, which is correct for one read-back but
    // silently reuses the same target on the second (the wait then returns on the
    // previous credit and reads a stale buffer). The fill arm makes one call, so
    // its behaviour is unchanged.
    uint64_t rx_target = cgi_rx.current_value;
    auto d2h = [&](uint64_t va, void * host, uint32_t bytes) -> bool {
        if (!rxbuf_ok || bytes > 0x10000u) {
            return false;
        }
        const uint64_t target0 = ++rx_target;
        const unsigned ra      = si_rx.command_alignment ? si_rx.command_alignment : 256u;
        const unsigned rsub    = si_rx.submission_alignment ? si_rx.submission_alignment : 1u;
        uint8_t *      R       = (uint8_t *) ccb_rx_bi.host_address;
        unsigned       ro      = 0;
        auto rplace = [&](unsigned & o) {
            if ((o % ra) + psz <= ra) {
                return;
            }
            const unsigned rem = ra - (o % ra);
            memset(R + o, 0, rem);
            if (rem >= 4) {
                const uint32_t nop = sched_nop_word((rem - 4) / 4);
                memcpy(R + o, &nop, 4);
            }
            o += rem;
        };
        rplace(ro);
        h295_pdma_pkt * t = (h295_pdma_pkt *) (R + ro);
        memset(t, 0, psz);
        t->d0            = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_RX << 5);
        t->d1            = 1u << 18;
        t->src_addr      = va;
        t->dst_addr      = rxbuf_bi.device_address;
        t->transfer_size = bytes;
        ro += psz;
        rplace(ro);
        h295_pdma_pkt * b = (h295_pdma_pkt *) (R + ro);
        memset(b, 0, psz);
        b->d0       = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_RX << 5) | (1u << 10);
        b->d1       = 1u << 18;
        b->pay_addr = cgi_rx.index_in_scheduler;
        ro += psz;
        const int rc = stream_submit(st_rx, ro, rsub);
        const int w  = (rc == 0) ? cg_wait(cg_rx, target0, 5000000) : -99;
        memcpy(host, rxbuf_bi.host_address, bytes);
        printf("[H637] d2h verify %u B @0x%llx: submit=%d wait=%d\n", bytes,
               (unsigned long long) va, rc, w);
        return rc == 0 && w == 0;
    };

    // ---- 4. the buffers: src + dst in hbm_shared, stage + rxbuf in host_shared
    const uint64_t max_bytes = 64 * MiB;
    void *         srcb = nullptr, * dstb = nullptr, * stageb = nullptr;
    scal_buffer_info src_bi{}, dst_bi{}, stage_bi{};
    const bool bufs_ok = alloc_buf(dp, max_bytes, &srcb) == 0 && srcb != nullptr &&
                         alloc_buf(dp, max_bytes, &dstb) == 0 && dstb != nullptr &&
                         alloc_buf(hp, max_bytes, &stageb) == 0 && stageb != nullptr &&
                         buf_info(srcb, &src_bi) == 0 && buf_info(dstb, &dst_bi) == 0 &&
                         buf_info(stageb, &stage_bi) == 0 && src_bi.device_address != 0 &&
                         dst_bi.device_address != 0 && stage_bi.device_address != 0 &&
                         stage_bi.host_address != nullptr;
    if (!bufs_ok) {
        printf("[H637 FAIL] operand buffers (hbm_shared src/dst 64 MiB + host_shared stage) — if "
               "this is the operand alloc, the pool is the shipped 128 MB default: point "
               "SCAL_CFG_OVERRIDE_PATH at scal_patch_256.json (§11.112). No submit made\n");
        return finish(1);
    }
    uint8_t * S = (uint8_t *) stage_bi.host_address;
    for (size_t i = 0; i < (size_t) max_bytes; ++i) {
        S[i] = (uint8_t) ((i * 131u + 0x5Au) ^ (i >> 8));
    }
    printf("[H637] buffers: src dev 0x%llx | dst dev 0x%llx | stage dev 0x%llx host %p\n",
           (unsigned long long) src_bi.device_address, (unsigned long long) dst_bi.device_address,
           (unsigned long long) stage_bi.device_address, stage_bi.host_address);

    struct fill_cell {
        size_t       bytes;
        uint32_t     reps;
        const char * tag;
    };
    const fill_cell cells[] = { { 4 * MiB, 1, "4MiB" },
                                { 64 * MiB, 1, "64MiB" },
                                { 64 * MiB, 16, "1GiB-traffic" } };
    const uint32_t timeout_us = env_u32("GAUDI_H637_TIMEOUT_US", 5000000u);

    // initialize src from the stage (an untimed PDMA h2d) so a D2D copy moves
    // real bytes, never a pre-zeroed page.
    run_copy(SCHED_GROUP_PDMA_TX_DATA, stage_bi.device_address, src_bi.device_address, (size_t) max_bytes,
             1, "PDMA-h2d", "init-src", timeout_us);

    if (strcmp(arm_s, "fill") == 0) {
        for (const fill_cell & c : cells) {
            run_copy(SCHED_GROUP_PDMA_TX_DATA, stage_bi.device_address, dst_bi.device_address, c.bytes,
                     c.reps, "PDMA-h2d", c.tag, timeout_us);
        }
        // prove the h2d path landed: the 4 MiB dst must equal the stage pattern
        std::vector<uint8_t> got(4096, 0);
        const bool           rb = d2h(dst_bi.device_address, got.data(), 4096);
        const bool           eq = rb && memcmp(got.data(), S, 4096) == 0;
        printf("[H637] PDMA-h2d landing check (dst[0..4KiB] vs stage): %s\n",
               eq ? "MATCH" : (rb ? "MISMATCH" : "not read"));
        for (const fill_cell & c : cells) {
            run_copy(SCHED_GROUP_PDMA_TX_DATA, src_bi.device_address, dst_bi.device_address, c.bytes,
                     c.reps, "PDMA-d2d", c.tag, timeout_us);
        }
        printf("[H637 DONE] fill arm: PDMA h2d + PDMA d2d above (GB/s = payload/time)\n");
        return finish(0);
    }

    if (strcmp(arm_s, "edma") == 0) {
        for (const fill_cell & c : cells) {
            run_copy(SCHED_GROUP_EDMA_COMPUTE, src_bi.device_address, dst_bi.device_address, c.bytes,
                     c.reps, "EDMA-d2d", c.tag, timeout_us);
        }
        printf("[H637 DONE] edma arm: SCHED_GROUP_EDMA_COMPUTE dispatch on compute0 above\n");
        return finish(0);
    }

    if (strcmp(arm_s, "rawedma") == 0) {
        // ── h647: raw QMAN EDMA into a scal pool's DEVICE VA ────────────────
        // The `engine` rung measured 621.8 GB/s of raw QMAN EDMA (4 channels,
        // qids 8/12/48/52) into an *hlthunk* DRAM buffer; the `fill` arm measured
        // only 25.6 GB/s of PDMA d2d into the scal pool. This arm is the untried
        // cross: the SAME raw QMAN EDMA with scal-pool device VAs as its operands.
        //
        // GAUDI_H637_POOL=global targets global_hbm (region 0, the 48 GiB vendor
        // operand pool, region_base 0 = not core-mapped, operands reached by their
        // 64-bit device VA through the HMMU). hbm (the h637 control) targets
        // hbm_shared (region 5). GAUDI_H637_DSTFORM=dev (default) | core is the
        // ONE address-form fallback (core = the low 32 of the device VA).
        //
        // h647 run 1: the dev-form copy LANDED (tail 4 KiB matched) but the CS
        // never credited after scal_init (wait=NO-CREDIT), and the pdma_rx stream
        // then timed out. So the landing time is measured here out-of-band by
        // polling the window tail with READBLOCK, and every byte check is
        // READBLOCK (the raw_mme read-back path), never the wedged pdma_rx.
        const char * dstform = getenv("GAUDI_H637_DSTFORM");
        const bool   core_form = dstform != nullptr && strcmp(dstform, "core") == 0;
        const char * pool_s    = getenv("GAUDI_H637_POOL");
        const bool   global_pool = pool_s != nullptr && strcmp(pool_s, "global") == 0;

        const size_t tile = (size_t) max_bytes;  // stage/pattern period (64 MiB)
        size_t payload = (size_t) env_u32("GAUDI_H637_MB", global_pool ? 256u : 64u) << 20;
        if (!global_pool && payload > tile) {
            payload = tile;  // the hbm src/dst are the 64 MiB buffers allocated above
        }
        if (payload > (512u << 20)) {
            payload = 512u << 20;  // CB stride cap
        }
        payload &= ~(size_t) 0xFFFFu;  // a 64 KiB multiple

        void *           src2 = nullptr, * dst2 = nullptr;
        scal_buffer_info src2_bi{}, dst2_bi{};
        if (global_pool) {
            const bool ok = alloc_buf(gp, payload, &src2) == 0 && src2 != nullptr &&
                            alloc_buf(gp, payload, &dst2) == 0 && dst2 != nullptr &&
                            buf_info(src2, &src2_bi) == 0 && buf_info(dst2, &dst2_bi) == 0 &&
                            src2_bi.device_address != 0 && dst2_bi.device_address != 0;
            if (!ok) {
                printf("[H637 FAIL] rawedma global_hbm src/dst %zu MiB — no submit made\n", payload >> 20);
                return finish(1);
            }
            // fill the global source with the 64 MiB stage pattern, tiled
            for (size_t o = 0; o < payload; o += tile) {
                const size_t n = std::min(tile, payload - o);
                if (!run_copy(SCHED_GROUP_PDMA_TX_DATA, stage_bi.device_address,
                              src2_bi.device_address + o, n, 1, "PDMA-h2d", "fill-src", timeout_us)) {
                    printf("[H637 FAIL] rawedma global src fill — no submit made\n");
                    return finish(1);
                }
            }
        } else {
            src2_bi = src_bi;  // hbm_shared src, already carrying the stage pattern
            dst2_bi = dst_bi;
        }

        const uint64_t src_xfer = core_form ? (uint64_t) (uint32_t) src2_bi.device_address
                                            : src2_bi.device_address;
        const uint64_t dst_xfer = core_form ? (uint64_t) (uint32_t) dst2_bi.device_address
                                            : dst2_bi.device_address;
        const uint64_t dst_dev  = dst2_bi.device_address;  // out-of-band readback address
        const uint32_t qids[4]  = { 8u, 12u, 48u, 52u };    // EDMA, 4 channels (5+ time out)
        const uint64_t pkt      = 64u * 1024u;              // 64 KiB packets (proven)
        const uint64_t slice    = (((uint64_t) payload / 4u) / pkt) * pkt;
        const size_t   stride   = 0x10000u;                 // 64 KiB per CB
        const size_t   cbimg_bytes = stride * 4u;           // 256 KiB total

        void *           cbb = nullptr, * cbst = nullptr;
        scal_buffer_info cbb_bi{}, cbst_bi{};
        const bool cb_ok = alloc_buf(dp, cbimg_bytes, &cbb) == 0 && cbb != nullptr &&
                           buf_info(cbb, &cbb_bi) == 0 && cbb_bi.device_address != 0 &&
                           alloc_buf(hp, cbimg_bytes, &cbst) == 0 && cbst != nullptr &&
                           buf_info(cbst, &cbst_bi) == 0 && cbst_bi.host_address != nullptr &&
                           cbst_bi.device_address != 0;
        if (!cb_ok) {
            printf("[H637 FAIL] rawedma CB buffers (hbm %p host %p) — no submit made\n", cbb, cbst);
            return finish(1);
        }

        std::vector<uint8_t> cbimg(cbimg_bytes, 0);
        uint32_t             cb_sizes[4] = {};
        bool                 build_ok    = true;
        for (uint32_t i = 0; i < 4; i++) {
            cb::builder    b;
            const uint64_t lo = (uint64_t) i * slice;
            const uint64_t hi = (i == 3) ? (uint64_t) payload : lo + slice;  // last takes the rest
            for (uint64_t o = lo; o < hi; o += pkt) {
                const uint32_t n = (uint32_t) std::min<uint64_t>(pkt, hi - o);
                b.lin_dma(src_xfer + o, dst_xfer + o, n, cb::barrier::none);
            }
            b.align_to(64);
            cb_sizes[i] = (uint32_t) b.bytes().size();
            build_ok    = build_ok && cb_sizes[i] <= stride;
            if (build_ok) {
                memcpy(cbimg.data() + i * stride, b.bytes().data(), cb_sizes[i]);
            }
        }
        if (!build_ok) {
            printf("[H637 FAIL] rawedma CB build overflow — no submit made\n");
            return finish(1);
        }
        memcpy(cbst_bi.host_address, cbimg.data(), cbimg_bytes);
        printf("[H637] rawedma pool=%s form=%s src 0x%llx -> dst 0x%llx | qids 8/12/48/52 | "
               "%zu MiB in %llu KiB packets | CBs %u/%u/%u/%u B\n",
               global_pool ? "global_hbm" : "hbm_shared", core_form ? "core" : "dev",
               (unsigned long long) src_xfer, (unsigned long long) dst_xfer, payload >> 20,
               (unsigned long long) (pkt >> 10), cb_sizes[0], cb_sizes[1], cb_sizes[2], cb_sizes[3]);

        // publish the CB image into pool HBM with scal PDMA h2d (the h627 path)
        if (!run_copy(SCHED_GROUP_PDMA_TX_DATA, cbst_bi.device_address, cbb_bi.device_address,
                      cbimg_bytes, 1, "PDMA-h2d", "cb-img", timeout_us)) {
            printf("[H637 FAIL] rawedma CB publish — no submit made\n");
            return finish(1);
        }
        {
            uint8_t back[0x4000];
            bool    landed = true;
            for (size_t off = 0; off < cbimg_bytes && landed; off += 0x4000u) {
                const uint32_t n = (uint32_t) std::min<size_t>(0x4000u, cbimg_bytes - off);
                landed = gaudi_cfg_read_block(fd, cbb_bi.device_address + off, back, n) &&
                         memcmp(back, cbimg.data() + off, n) == 0;
            }
            printf("[H637] rawedma CB image read back %s\n", landed ? "MATCH" : "MISMATCH");
            if (!landed) {
                printf("[H637 FAIL] CB image did not land — no submit made\n");
                return finish(1);
            }
        }

        // source pattern check (d2h while the pdma_rx stream is still clean)
        {
            std::vector<uint8_t> got(0x4000u, 0);
            const bool           rb = d2h(src2_bi.device_address, got.data(), (uint32_t) got.size());
            printf("[H637] rawedma source pattern (head 16KiB): %s\n",
                   rb ? (memcmp(got.data(), S, got.size()) == 0 ? "MATCH" : "MISMATCH") : "not read");
        }

        hlthunk_session::cb_at cbs[4];
        for (uint32_t i = 0; i < 4; i++) {
            cbs[i] = { cbb_bi.device_address + (uint64_t) i * stride, cb_sizes[i], qids[i] };
        }

        const uint32_t wait_ms = env_u32("GAUDI_H637_WAIT_MS", 200u);
        const uint32_t poll_ms = env_u32("GAUDI_H637_POLL_MS", 3000u);
        const auto     t0      = std::chrono::steady_clock::now();
        const uint64_t seq     = rq->submit_at_group(cbs, 4);

        // poll the window tail until it carries the pattern; that time bounds the
        // copy's landing (a wait() cannot: the CS never credits after scal_init)
        bool   tail_landed = false;
        double land        = -1.0;
        uint32_t polls     = 0;
        {
            const auto deadline = t0 + std::chrono::milliseconds(poll_ms);
            while (seq != 0 && std::chrono::steady_clock::now() < deadline) {
                uint8_t    back[4096];
                const size_t toff = (size_t) payload - sizeof(back);
                ++polls;
                if (gaudi_cfg_read_block(fd, dst_dev + toff, back, (uint32_t) sizeof(back)) &&
                    memcmp(back, S + (toff % tile), sizeof(back)) == 0) {
                    tail_landed = true;
                    land = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    break;
                }
            }
        }
        // the completion question, probed AFTER the landing so it cannot inflate land
        uint32_t   st       = 0;
        const bool credited = seq != 0 && rq->wait(seq, (uint64_t) wait_ms * 1000u, &st);
        const double gbs    = (land > 0.0) ? ((double) payload / land) / 1e9 : 0.0;
        printf("[H637] EDMA-raw pool=%s dst=%s %zu MiB | submit=%s wait=%s st=%u | "
               "land<=%.3f ms (%u polls) | rate %s%.1f GB/s\n",
               global_pool ? "global_hbm" : "hbm_shared", core_form ? "core" : "dev", payload >> 20,
               seq != 0 ? "ok" : "REJECTED", credited ? "CREDIT" : "NO-CREDIT", st,
               land > 0.0 ? land * 1e3 : -1.0, polls, credited ? "=" : ">=", gbs);

        // byte-for-byte across the window, out-of-band (READBLOCK)
        const size_t nchk  = 0x4000u;
        const size_t checks[3] = { 0, payload / 2, payload - nchk };
        bool         all_match = true;
        for (int k = 0; k < 3; k++) {
            uint8_t    back[0x4000];
            const bool rb = gaudi_cfg_read_block(fd, dst_dev + checks[k], back, (uint32_t) nchk);
            const bool m  = rb && memcmp(back, S + (checks[k] % tile), nchk) == 0;
            all_match     = all_match && m;
            printf("[H637] rawedma dst @%zu MiB: %s\n", checks[k] >> 20,
                   rb ? (m ? "MATCH" : "MISMATCH") : "not read");
        }
        {
            uint8_t    back[4096];
            const size_t toff = (size_t) payload - sizeof(back);
            const bool rb = gaudi_cfg_read_block(fd, dst_dev + toff, back, (uint32_t) sizeof(back));
            const bool m  = rb && memcmp(back, S + (toff % tile), sizeof(back)) == 0;
            all_match     = all_match && m;
            printf("[H637] rawedma dst [last 4KiB]: %s\n", rb ? (m ? "MATCH" : "MISMATCH") : "not read");
        }
        printf("[H637 %s] rawedma: raw QMAN EDMA %s the %s pool's %s (rate %s%.1f GB/s, "
               "completion %s)\n", all_match ? "PASS" : "FAIL", all_match ? "WROTE" : "did NOT write",
               global_pool ? "global_hbm" : "hbm_shared", core_form ? "core VA" : "device VA",
               credited ? "=" : ">=", gbs, credited ? "credited" : "NO-CREDIT");
        (void) tail_landed;
        return finish(all_match ? 0 : 2);
    }


    printf("[H637 FAIL] unknown arm '%s' (ceiling|fill|edma|rawedma)\n", arm_s);
    return finish(2);
}

int rung_mme_chain() {
    constexpr uint32_t QID        = GAUDI2_QID_DCORE0_MME_0_0;  // 16
    constexpr uint32_t SOB_ID     = 0x400u;
    constexpr uint32_t H289_SOB32 = 0xFC101000u;  // smsync::sob_addr(dcore0, 0x400) low 32
    constexpr size_t REGION_BYTES = 0x2000u;
    constexpr size_t A_OFF = 0x02000u, A_BYTES = 0x40000u;  // 512 x 256 f16
    constexpr size_t B_OFF = 0x42000u, B_BYTES = 0x20000u;  // 256 x 256 f16
    constexpr size_t C_OFF = 0x62000u, C_BYTES = 0x80000u;  // 262144 f16 (2x output)
    constexpr size_t BUF_BYTES = 0xE2000u;
    constexpr size_t CCB_BYTES = 0x10000u;

    const char * arm_s = getenv("GAUDI_CHAIN_ARM");
    const bool   do_control = !(arm_s != nullptr && strcmp(arm_s, "stale") == 0);

    if (on_stub()) {
        printf("[CHAIN] card-only rung: the stub cannot answer whether the MME sees the TPC's bytes\n");
        return 1;
    }

    // ---- 0. the scal runtime (dlopen: scal.h is not installed in the image) --
    void * hscal = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (hscal == nullptr) {
        printf("[CHAIN FAIL] libscal.so not loadable (%s) — no submit made\n", dlerror());
        return 1;
    }
    using scal_init_fn       = int (*)(int, const char *, void **, void *);
    using scal_destroy_fn    = int (*)(void *);
    using scal_get_pool_fn   = int (*)(void *, const char *, void **);
    using scal_alloc_fn      = int (*)(void *, uint64_t, void **);
    using scal_info_fn       = int (*)(void *, void *);
    using scal_get_stream_fn = int (*)(void *, const char *, void **);
    using scal_prio_fn       = int (*)(void *, unsigned);
    using scal_setbuf_fn     = int (*)(void *, void *);
    using scal_sinfo_fn      = int (*)(void *, h295_scal_stream_info *);
    using scal_get_cg_fn     = int (*)(void *, const char *, void **);
    using scal_cginfo_fn     = int (*)(void *, h295_scal_cg_info *);
    using scal_submit_fn     = int (*)(void *, unsigned, unsigned);
    using scal_cgwait_fn     = int (*)(void *, uint64_t, uint64_t);
    auto scal_init     = (scal_init_fn) dlsym(hscal, "scal_init");
    auto scal_destroy  = (scal_destroy_fn) dlsym(hscal, "scal_destroy");
    auto get_pool      = (scal_get_pool_fn) dlsym(hscal, "scal_get_pool_handle_by_name");
    auto alloc_buf     = (scal_alloc_fn) dlsym(hscal, "scal_allocate_buffer");
    auto buf_info      = (scal_info_fn) dlsym(hscal, "scal_buffer_get_info");
    auto get_stream    = (scal_get_stream_fn) dlsym(hscal, "scal_get_stream_handle_by_name");
    auto stream_prio   = (scal_prio_fn) dlsym(hscal, "scal_stream_set_priority");
    auto stream_setbuf = (scal_setbuf_fn) dlsym(hscal, "scal_stream_set_commands_buffer");
    auto stream_info   = (scal_sinfo_fn) dlsym(hscal, "scal_stream_get_info");
    auto get_cg        = (scal_get_cg_fn) dlsym(hscal, "scal_get_completion_group_handle_by_name");
    auto cg_info       = (scal_cginfo_fn) dlsym(hscal, "scal_completion_group_get_info");
    auto stream_submit = (scal_submit_fn) dlsym(hscal, "scal_stream_submit");
    auto cg_wait       = (scal_cgwait_fn) dlsym(hscal, "scal_completion_group_wait");
    if (!scal_init || !scal_destroy || !get_pool || !alloc_buf || !buf_info || !get_stream ||
        !stream_prio || !stream_setbuf || !stream_info || !get_cg || !cg_info || !stream_submit || !cg_wait) {
        printf("[CHAIN FAIL] libscal.so lacks the init/stream/cg symbols — no submit made\n");
        return 1;
    }

    const int fd = open_device_retry();
    if (fd < 0) {
        printf("[CHAIN FAIL] no device — no submit made\n");
        return 1;
    }
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        printf("[CHAIN FAIL] debug mode — no submit made\n");
        hlthunk_close(fd);
        return 1;
    }

    // the backend launcher over this fd (the TPC producer). Created AFTER
    // scal_init; if its post-init submission faults, that names the
    // launcher/scal coexistence, and the sentinel fallback below still reports.
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        printf("[CHAIN FAIL] session\n");
        hlthunk_close(fd);
        return 1;
    }

    void * sh = nullptr;
    auto finish = [&](int rc) {
        if (sh != nullptr) {
            scal_destroy(sh);
            sh = nullptr;
        }
        hlthunk_close(fd);
        return rc;
    };

    const int init_rc = scal_init(fd, ":/default.json", &sh, nullptr);
    printf("[CHAIN] scal_init rc=%d\n", init_rc);
    if (init_rc != 0) {
        printf("[CHAIN FAIL] scal_init refused — no submit made\n");
        return finish(1);
    }

    struct scal_buffer_info {
        void *   pool;
        uint32_t core_address;
        void *   host_address;
        uint64_t device_address;
    };
    void *           hp = nullptr, * dp = nullptr;
    void *           ccb = nullptr, * ring = nullptr, * buf = nullptr;
    scal_buffer_info ccb_bi{}, ring_bi{}, data_bi{};
    const bool pools_ok = get_pool(sh, "host_shared", &hp) == 0 && hp != nullptr &&
                          get_pool(sh, "hbm_shared", &dp) == 0 && dp != nullptr;
    const bool alloc_ok = pools_ok && alloc_buf(hp, CCB_BYTES, &ccb) == 0 && ccb != nullptr &&
                          alloc_buf(hp, 0x20000u, &ring) == 0 && ring != nullptr &&
                          alloc_buf(dp, BUF_BYTES, &buf) == 0 && buf != nullptr &&
                          buf_info(ccb, &ccb_bi) == 0 && buf_info(ring, &ring_bi) == 0 &&
                          buf_info(buf, &data_bi) == 0 && ccb_bi.host_address != nullptr &&
                          ring_bi.host_address != nullptr && data_bi.device_address != 0;
    if (!alloc_ok) {
        printf("[CHAIN FAIL] scal pool/buffers — no submit made\n");
        return finish(1);
    }
    const uint64_t region_va = data_bi.device_address;
    const uint64_t a_va      = region_va + A_OFF;
    const uint64_t b_va      = region_va + B_OFF;
    const uint64_t c_va      = region_va + C_OFF;

    void *             cg = nullptr, * st = nullptr;
    h295_scal_cg_info  cgi{};
    h295_scal_stream_info si{};
    const int cg_rc    = get_cg(sh, "compute_completion_queue0", &cg);
    const int cgi_rc   = (cg_rc == 0 && cg != nullptr) ? cg_info(cg, &cgi) : -1;
    const int st_rc    = get_stream(sh, "compute0", &st);
    const int prio_rc  = (st_rc == 0 && st) ? stream_prio(st, 1) : -1;
    const int buf_rc   = (st_rc == 0 && st) ? stream_setbuf(st, ccb) : -1;
    const int sinfo_rc = (buf_rc == 0) ? stream_info(st, &si) : -1;
    if (cg_rc != 0 || cg == nullptr || cgi_rc != 0 || st_rc != 0 || st == nullptr || buf_rc != 0 ||
        sinfo_rc != 0 || cgi.index_in_scheduler != 0) {
        printf("[CHAIN FAIL] compute0 stream / completion group (cg=%d cgi=%d st=%d buf=%d info=%d idx=%u)\n",
               cg_rc, cgi_rc, st_rc, buf_rc, sinfo_rc, cgi.index_in_scheduler);
        return finish(1);
    }
    printf("[CHAIN] pool region 0x%llx A 0x%llx B 0x%llx C 0x%llx | cg idx %u | sub_align %u cmd_align %u\n",
           (unsigned long long) region_va, (unsigned long long) a_va, (unsigned long long) b_va,
           (unsigned long long) c_va, cgi.index_in_scheduler, si.submission_alignment, si.command_alignment);

    // ---- the CB: h289's 768-B GEMM descriptor at region+0x820 ----------------
    const uint32_t sob32 = (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(QID), SOB_ID) & 0xFFFFFFFFu);
    if (sob32 != H289_SOB32) {
        printf("[CHAIN FAIL] SOB low32 0x%08x != 0x%08x — the CB would not be h289's\n", sob32, H289_SOB32);
        return finish(1);
    }
    uint32_t desc[DESC_DW];
    mme_build_mul_desc(desc, a_va, b_va, c_va, sob32, 8u);
    cb::builder cbb;
    cbb.wreg_bulk(0xB008u, desc, DESC_DW, cb::barrier::none);
    cbb.wreg32(0xB004u, 0x3FFu, cb::barrier::none);
    cbb.align_to(64);
    if (cbb.bytes().size() != 768) {
        printf("[CHAIN FAIL] CB %zu != 768 — no submit made\n", cbb.bytes().size());
        return finish(1);
    }

    // ---- ECB lists in the host_shared ring; the compute0 program --------------
    uint8_t * rhost   = (uint8_t *) ring_bi.host_address;
    const uint32_t ring_core = ring_bi.core_address;
    const uint32_t dyn_core  = ring_core + 0x10000u;
    const uint32_t stat_core = ring_core + 0x10100u;
    if (ecb::build_dynamic_ecb_list(rhost + 0x10000, ecb::DYNAMIC_LIST_SIZE) == 0) {
        printf("[CHAIN FAIL] dynamic ECB list build\n");
        return finish(1);
    }
    const ecb::static_desc sd = { 768, RECIPE_IDX_PATCHING, 0x820, 0xFE };
    if (ecb::build_static_ecb_list(rhost + 0x10100, ECB_CHUNK_SIZE, &sd, 1) == 0) {
        printf("[CHAIN FAIL] static ECB list build\n");
        return finish(1);
    }
    ecb::compute_launch launch = {};
    launch.recipe_base            = region_va;  // cb_va - 0x820
    launch.recipe_base_index      = RECIPE_IDX_PATCHING;
    launch.engine_group           = SCHED_GROUP_MME_COMPUTE;
    launch.dynamic_list_core_addr = dyn_core;
    launch.static_list_core_addr  = stat_core;
    launch.static_list_bytes      = ECB_CHUNK_SIZE;
    launch.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;
    launch.barriers.present                        = 1;
    launch.barriers.alloc.comp_group_index         = 0;
    launch.barriers.alloc.target_value             = 5;
    launch.barriers.alloc.rel_so_set               = 1;
    launch.barriers.alloc.allocate_so_set          = 1;
    launch.barriers.alloc.num_engine_group_type    = 1;
    launch.barriers.alloc.engine_group_type[0]     = SCHED_GROUP_MME_COMPUTE;
    launch.barriers.dispatch.num_engine_group_type = 1;
    launch.barriers.dispatch.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;
    uint8_t        program[ecb::LAUNCH_PROGRAM_BARRIER_SIZE] = {};
    const uint32_t np = ecb::build_compute_launch(program, sizeof(program), launch);
    if (np == 0 || np > 256) {
        printf("[CHAIN FAIL] compute launch program build (%u)\n", np);
        return finish(1);
    }

    uint8_t *      P     = (uint8_t *) ccb_bi.host_address;
    uint8_t *      stg   = nullptr;
    scal_buffer_info stg_bi{};
    void *         stgb = nullptr;
    if (alloc_buf(hp, BUF_BYTES, &stgb) != 0 || stgb == nullptr || buf_info(stgb, &stg_bi) != 0) {
        printf("[CHAIN FAIL] staging buffer\n");
        return finish(1);
    }
    stg = (uint8_t *) stg_bi.host_address;

    unsigned off    = 0;
    unsigned target = 0;
    const unsigned align = si.command_alignment ? si.command_alignment : 256u;

    auto pdma = [&](const void * src, uint64_t dst_off, uint32_t len) -> bool {
        memset(stg, 0, len);
        memcpy(stg, src, len);
        const unsigned psz = (unsigned) sizeof(h295_pdma_pkt);
        if ((off % align) + 2 * psz > align) {
            const unsigned rem = align - (off % align);
            memset(P + off, 0, rem);
            if (rem >= 4) { const uint32_t nop = sched_nop_word((rem - 4) / 4); memcpy(P + off, &nop, 4); }
            off += rem;
        }
        h295_pdma_pkt * t = (h295_pdma_pkt *) (P + off);
        memset(t, 0, psz);
        t->d0 = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_TX_DATA << 5);
        t->d1 = 1u << 18;
        t->src_addr = stg_bi.device_address;
        t->dst_addr = data_bi.device_address + dst_off;
        t->transfer_size = len;
        off += psz;
        h295_pdma_pkt * b = (h295_pdma_pkt *) (P + off);
        memset(b, 0, psz);
        b->d0 = SCHED_CMD_PDMA_BATCH_TRANSFER | (SCHED_GROUP_PDMA_TX_DATA << 5) | (1u << 10);
        b->d1 = 1u << 18;
        b->pay_addr = cgi.index_in_scheduler;
        off += psz;
        const int rc = stream_submit(st, off, si.submission_alignment);
        target++;
        const int w = (rc == 0) ? cg_wait(cg, target, 5000000) : -99;
        if (rc != 0 || w != 0) {
            return false;
        }
        // verify the copy landed: read the staged bytes back and compare
        std::vector<uint8_t> chk(len);
        for (uint32_t o = 0; o < len; o += 0x4000u) {
            const uint32_t c = (len - o < 0x4000u) ? (len - o) : 0x4000u;
            if (!gaudi_cfg_read_block(fd, data_bi.device_address + dst_off + o, chk.data() + o, c)) {
                return false;
            }
        }
        return memcmp(chk.data(), src, len) == 0;
    };
    // pdma() returns "MISMATCH" on a readback disagreement; call it and check.

    auto cfg_read = [&](uint64_t va, void * dst, uint32_t bytes) -> bool {
        for (uint32_t o = 0; o < bytes; o += 0x4000u) {
            const uint32_t c = (bytes - o < 0x4000u) ? (bytes - o) : 0x4000u;
            if (!gaudi_cfg_read_block(fd, va + o, (uint8_t *) dst + o, c)) {
                return false;
            }
        }
        return true;
    };

    // MME dispatch: copy the program into the compute0 ring at the cursor,
    // submit, wait on the completion group. One call = one GEMM.
    auto mme_dispatch = [&]() -> int {
        if ((off % align) != 0) {
            const unsigned rem = align - (off % align);
            memset(P + off, 0, rem);
            off += rem;
        }
        memcpy(P + off, program, np);
        const int rc = stream_submit(st, off + np, si.submission_alignment);
        if (rc != 0) {
            return -1;
        }
        target++;
        return cg_wait(cg, target, 5000000);
    };

    auto measure_c = [&](const char * tag, const char * want_tag) -> bool {
        std::vector<uint16_t> got(C_BYTES / 2, 0);
        // The MME dispatch leaves the debug READBLOCK path blocked (measured:
        // the proven raw_mme rung's own C read gets rb=0 in this session), so
        // read C through the independent copy queue instead of READBLOCK.
        bool rbok = true;
        for (uint32_t o = 0; o < C_BYTES && rbok; o += 0x10000u) {
            const uint32_t n = (C_BYTES - o < 0x10000u) ? (uint32_t) (C_BYTES - o) : 0x10000u;
            rbok = sram_read(fd, sess, c_va + o, (uint8_t *) got.data() + o, n);
        }
        if (!rbok) {
            rbok = cfg_read(c_va, got.data(), (uint32_t) C_BYTES);
        }
        if (!rbok) {
            printf("[CHAIN] %s: C readback FAILED (both copy-queue and READBLOCK)\n", tag);
            return false;
        }
        const size_t gemm_out = (size_t) DIM_K * DIM_W;  // 131072
        const uint16_t w1536 = ggml_fp32_to_fp16(1536.0f);
        const uint16_t wneg768 = ggml_fp32_to_fp16(-768.0f);
        const uint16_t wsent = ggml_fp32_to_fp16(-1.0f);
        const uint16_t want = strcmp(want_tag, "1536") == 0 ? w1536
                            : strcmp(want_tag, "-768") == 0 ? wneg768 : wsent;
        size_t n_want = 0, n_bad = 0;
        for (size_t i = 0; i < gemm_out; i++) { (got[i] == want ? n_want : n_bad)++; }
        const bool ok = (n_bad == 0);
        printf("[CHAIN] %s: C[0..%zu] want(%s)=%s x%zu, bad x%zu\n", tag, gemm_out, want_tag,
               want_tag, n_want, n_bad);
        return ok;
    };

    int rc = 0;

    // declared here; the launcher is created after the safe MME read so a
    // launcher/scal-INIT coexistence fault cannot cost the MME result.
    launcher * l = nullptr;
    // the fill value (128 x f16 = 2.0) lives in the spare tail of the region
    // window (0x1C00..0x1D00; the CB ends at 0xB20), so the TPC producer reads
    // it from the same scal pool it writes B into — no post-scal_init devmem
    // allocation (that alloc returns 0 once scal owns the device memory).

    // ---- 2. stage the region (CB at +0x820, bit at +0x1C00), A/B/C ----------
    {
        std::vector<uint8_t> region(REGION_BYTES, 0);
        memcpy(region.data() + 0x820, cbb.bytes().data(), 768);  // recipe_base + 0x820
        std::vector<uint16_t> bit_host(128, ggml_fp32_to_fp16(2.0f));
        memcpy(region.data() + 0x1C00, bit_host.data(), 256);    // the fill value
        std::vector<uint16_t> a_host(A_BYTES / 2, ggml_fp32_to_fp16(3.0f));
        std::vector<uint16_t> b_sent(B_BYTES / 2, ggml_fp32_to_fp16(-1.0f));
        std::vector<uint16_t> c_sent(C_BYTES / 2, ggml_fp32_to_fp16(-1.0f));
        const bool rok = pdma(region.data(), 0, (uint32_t) REGION_BYTES);
        const bool aok = pdma(a_host.data(), A_OFF, (uint32_t) A_BYTES);
        const bool bok = pdma(b_sent.data(), B_OFF, (uint32_t) B_BYTES);
        const bool cok = pdma(c_sent.data(), C_OFF, (uint32_t) C_BYTES);
        printf("[CHAIN] stage CB=%s A=%s B(sentinel)=%s C(sentinel)=%s (target %u)\n",
               rok ? "MATCH" : "MISMATCH", aok ? "MATCH" : "MISMATCH", bok ? "MATCH" : "MISMATCH",
               cok ? "MATCH" : "MISMATCH", target);
        if (!rok || !aok || !cok) {
            printf("[CHAIN FAIL] operand/CB staging did not land — no MME dispatch\n");
            return finish(1);
        }
    }
    const uint64_t bit_va = region_va + 0x1C00u;

    // ---- 3. MME with B = -1 (the sentinel / stale measurement) --------------
    // The MME completion barrier does NOT retire on this carrier (measured: the
    // proven rung_raw_mme also waits -1, cg stalls at the PDMA count). So start
    // the cg wait, then READ C regardless — whether the engine computed is the
    // visibility datum, independent of retirement.
    int w_stale = mme_dispatch();
    const bool stale_c = measure_c("MME(B=-1)", "-768");
    printf("[CHAIN] MME stale: wait=%d retire=%s compute=%s\n", w_stale,
           w_stale == 0 ? "YES" : "NO", stale_c ? "C=-768" : "C-not-(-768)");

    // ---- 1. the TPC launcher (created after the safe MME read) --------------
    l = create_hlthunk_launcher(fd);
    printf("[CHAIN] launcher %s (fill value at pool 0x%llx)\n", l != nullptr ? "ready" : "NULL",
           (unsigned long long) bit_va);

    bool ctrl_c = false, tpc_fill_ok = false;
    int  w2 = -99;
    if (do_control) {
        // ---- 4. the TPC writes the pool B directly (the producer CS) --------
        gaudi_launch_desc d = {};
        d.kernel_name    = "mme_chain";
        d.index_space[0] = DIM_K / 128u;
        d.index_space[1] = DIM_C;
        d.tensors[0] = { bit_va, { 128, 0, 0, 0, 0 }, 2, {} };
        d.tensors[1] = { b_va, { DIM_K, DIM_C, 0, 0, 0 }, 2, {} };
        d.n_inputs  = 1;
        d.n_outputs = 1;
        const int lr = (l != nullptr) ? l->launch(d) : -1;
        const int sr = lr == 0 ? l->synchronize() : -1;
        std::vector<uint16_t> b_back(B_BYTES / 2, 0);
        const bool rb = sr == 0 &&
            (sram_read(fd, sess, b_va, b_back.data(), (size_t) B_BYTES) ||
             cfg_read(b_va, b_back.data(), (uint32_t) B_BYTES));
        size_t n2 = 0;
        for (auto v : b_back) { n2 += (v == ggml_fp32_to_fp16(2.0f)); }
        tpc_fill_ok = rb && n2 == b_back.size();
        printf("[CHAIN] TPC fill pool B: launch=%d sync=%d readback=%d 2.0 x%zu/%zu -> %s\n", lr, sr,
               rb ? 1 : 0, n2, b_back.size(), tpc_fill_ok ? "DIRECT" : "FAIL");
        if (!tpc_fill_ok) {
            // fallback: host-carry 2.0 into the pool B so the MME half still
            // reports even if the post-scal launcher cannot write the pool.
            std::vector<uint16_t> b_host(B_BYTES / 2, ggml_fp32_to_fp16(2.0f));
            const bool bok = pdma(b_host.data(), B_OFF, (uint32_t) B_BYTES);
            printf("[CHAIN] direct TPC fill failed; host-joined B fallback %s\n", bok ? "MATCH" : "MISMATCH");
        }
        // ---- 5. MME with B = the TPC's 2.0; read C REGARDLESS of retirement -
        w2 = mme_dispatch();
        ctrl_c = measure_c("MME(B=2.0)", "1536");
        printf("[CHAIN] MME ctrl: wait=%d retire=%s compute=%s | direct fill %s\n", w2,
               w2 == 0 ? "YES" : "NO", ctrl_c ? "C=1536" : "C-not-1536",
               tpc_fill_ok ? "OK" : "FALLBACK");
    }

    // ---- verdict ------------------------------------------------------------
    // Visibility (does the MME compute from pool B?) and retirement (does its
    // completion barrier fire?) are reported separately: on this carrier the
    // proven rung_raw_mme already shows the barrier does NOT retire, so a
    // visible-but-unretired result is the expected shape here.
    const bool vis_ok    = stale_c && ctrl_c;
    const bool retire_ok = (w_stale == 0) && (w2 == 0);
    if (!do_control) {
        printf("[CHAIN %s] stale-only: MME retire=%s compute=%s\n", stale_c ? "PASS" : "FAIL",
               w_stale == 0 ? "YES" : "NO", stale_c ? "C=-768" : "C-not-(-768)");
        if (l != nullptr) { delete l; }
        return finish(stale_c ? 0 : 1);
    }
    if (vis_ok && retire_ok && tpc_fill_ok) {
        printf("[CHAIN PASS] two-CS control: TPC wrote pool B, MME read it, C -768 -> 1536, retired\n");
        rc = 0;
    } else if (vis_ok && tpc_fill_ok) {
        printf("[CHAIN PARTIAL] VISIBILITY PROVEN: MME computes from the TPC's pool B (C -768 -> 1536), "
               "but the MME completion barrier does NOT RETIRE (stale wait=%d ctrl wait=%d). The chain's "
               "retire primitive (the ALLOC/DISPATCH barrier on the MME group) fails on this carrier.\n",
               w_stale, w2);
        rc = 2;
    } else if (stale_c && !ctrl_c) {
        printf("[CHAIN PARTIAL] MME reads pool B (C=-768) but the C=1536 read did not fire — data path incomplete\n");
        rc = 2;
    } else {
        printf("[CHAIN FAIL] MME did not compute from pool B (stale compute=%d ctrl compute=%d) — the MME "
               "operand read is not live on this run\n", stale_c, ctrl_c);
        rc = 1;
    }

    if (l != nullptr) { delete l; }
    return finish(rc);
}

// ── h196: is the strided RMS_NORM descriptor honoured? ─────────────────────
//
// The h192 strided body (kernels/rms_norm_f32_strided_gaudi2.c) and the shipped
// dense body (rms_norm_f32_gaudi2.c) are arithmetic twins: a 64-lane sum of
// squares over K, one v_f32_reduce_add, broadcast lane 0 (0x80), (sum/K + eps),
// v_rsqrt_f32, multiply. The only difference is the index space and the tensor
// coordinate: the strided body carries dim0 = ne1 (heads), dim1 = ne2 (tokens)
// and the tensor unit walks dims 1-2 through the descriptor's explicit ELEMENT
// strides {1, nb1/4, nb2/4} (gaudi-ops.cpp, GGML_OP_RMS_NORM).
//
// The falsifier is therefore bitwise equality on the same logical data: fill
// ONE physical buffer at the strided rows, build the dense twin by READING that
// buffer through the same stride map, launch both bodies, memcmp the outputs.
// A stride the descriptor ignores reads the 1.0e6f sentinel holes, so the row
// mean explodes and the output lands at ~1e6 -- loud, never a near-match.
//
// The three views are the sim's (kernels/tests/rms_norm_f32_test.cpp:206-220)
// so a card/sim disagreement cannot be a shape disagreement:
//   (a) {K=128, ne1=16, ne2=32} s1=128  s2=10240  eps 1e-6  delta q/k conv view
//   (b) {K=256, ne1=24, ne2=32} s1=512  s2=12288  eps 1e-5  full-attn Q view
//   (c) {K=64,  ne1=8,  ne2=4 } s1=128  s2=512    eps 1e-6  both axes gapped
// Case (c) deliberately aliases (s2 = 512 < ne1*s1 = 1024): the dense twin and
// the fp64 reference are built from the PHYSICAL buffer, exactly as the sim
// does (x.f32()[row + i]), never from the pre-alias generated values.
//
// Gate, pre-registered and not loosened: PASS iff 3/3 cases bitwise equal, 0
// sentinel-derived output cells (a cell whose logical row contains a sentinel
// hole), and fp64 max relative error <= 1e-6.
//
// Card-only: under the stub (or a launcher with no real device) the rung fails
// rather than letting the mock CPU-compute the two bodies, which would prove
// nothing about the device's descriptor walk.
//
// The sim's lcg_f32 lives in kernels/tests/sim_test.hpp, which this TU does not
// include; rms_lcg_f32 below is a verbatim local copy of it (same constants,
// same float rounding), so the device inputs land on the sim's exact values.
float rms_lcg_f32(uint32_t & seed) {
    seed = seed * 1664525u + 1013904223u;
    return ((float) (seed >> 8) / (float) (1 << 24) - 0.5f) * 2.0f;  // [-1, 1)
}

int rung_rms_strided_probe() {
    if (on_stub()) {
        printf("[RMS STRIDED] card-only rung: the stub mocks cannot prove the device descriptor "
               "(a CPU twin would prove nothing); run on the card\n");
        return 1;
    }

    struct rms_case {
        const char * tag;
        uint32_t     k, ne1, ne2, s1, s2;
        float        eps;
    };
    // (c)'s eps is what the sim passes for Dim1AndDim2Gap (rms_norm_f32_test.cpp:219).
    static const rms_case cases[3] = {
        { "(a)", 128, 16, 32, 128, 10240, 1.0e-6f },
        { "(b)", 256, 24, 32, 512, 12288, 1.0e-5f },
        { "(c)", 64, 8, 4, 128, 512, 1.0e-6f },
    };

    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr || !l->real_device()) {
        printf("[RMS STRIDED FAIL] no real TPC launcher (card-only rung)\n");
        return 1;
    }
    // The driver allows one hlthunk_open per device per process (gaudi-launch.h
    // and rung_host_map), so the operand session is the launcher's own fd.
    const int fd = l->device_fd();
    if (fd < 0) {
        printf("[RMS STRIDED FAIL] launcher has no device fd\n");
        return 1;
    }
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        printf("[RMS STRIDED FAIL] operand session\n");
        return 1;
    }

    auto align64 = [](uint64_t x) { return (x + 63u) & ~(uint64_t) 63u; };

    uint32_t bitwise_eq = 0;
    uint64_t sentinel_total = 0;
    double   worst_rel = 0.0;

    for (const rms_case & c : cases) {
        const uint64_t rows     = (uint64_t) c.ne1 * c.ne2;
        const uint64_t span     = (uint64_t) (c.ne2 - 1) * c.s2 + (uint64_t) (c.ne1 - 1) * c.s1 + c.k;
        const uint64_t in_bytes = span * 4;
        const uint64_t mat_bytes = rows * c.k * 4;

        // host side: one physical input (sentinel holes), the dense twin, two outputs
        std::vector<float>  x_phys((size_t) span, 1.0e6f);
        std::vector<float>  x_dense((size_t) rows * c.k, 0.0f);
        std::vector<float>  out_s((size_t) rows * c.k, 0.0f);
        std::vector<float>  out_d((size_t) rows * c.k, 0.0f);
        std::vector<double> ref((size_t) rows * c.k, 0.0);

        uint32_t seed = 0x52534D53u;  // "RSMS", the sim's strided seed
        for (uint32_t t = 0; t < c.ne2; t++) {
            for (uint32_t h = 0; h < c.ne1; h++) {
                const uint64_t row = (uint64_t) h * c.s1 + (uint64_t) t * c.s2;
                for (uint32_t i = 0; i < c.k; i++) {
                    x_phys[(size_t) row + i] = rms_lcg_f32(seed) * 3.0f;
                }
            }
        }

        // Dense twin + fp64 reference: read the PHYSICAL buffer through the
        // stride map (case (c) aliases rows, so the generated values are stale).
        uint32_t sentinel_cells = 0;
        for (uint32_t t = 0; t < c.ne2; t++) {
            for (uint32_t h = 0; h < c.ne1; h++) {
                const size_t row = (size_t) h * c.s1 + (size_t) t * c.s2;
                const size_t dst = ((size_t) t * c.ne1 + h) * c.k;
                bool         hole = false;
                double       sum  = 0.0;
                for (uint32_t i = 0; i < c.k; i++) {
                    const float v = x_phys[row + i];
                    if (v == 1.0e6f) {
                        hole = true;
                    }
                    x_dense[dst + i] = v;
                    sum += (double) v * (double) v;
                }
                const double scale = 1.0 / std::sqrt(sum / (double) c.k + (double) c.eps);
                for (uint32_t i = 0; i < c.k; i++) {
                    ref[dst + i] = (double) x_phys[row + i] * scale;
                }
                if (hole) {
                    sentinel_cells += c.k;
                }
            }
        }

        // device operands: one allocation, 64-byte-aligned segments (the same
        // one-alloc form rung_add_launch/rung_host_map use)
        const uint64_t eps_bytes = 64;
        const uint64_t total = align64(in_bytes) + 3 * align64(mat_bytes) + align64(eps_bytes);
        const uint64_t h_mem = hlthunk_device_memory_alloc(fd, total, 0, true, false);
        const uint64_t va    = h_mem != 0 ? hlthunk_device_memory_map(fd, h_mem, 0) : 0;
        if (va == 0) {
            printf("[RMS STRIDED FAIL] %s device alloc (%llu B)\n", c.tag, (unsigned long long) total);
            return 1;
        }
        const uint64_t x_va  = va;
        const uint64_t xd_va = x_va + align64(in_bytes);
        const uint64_t os_va = xd_va + align64(mat_bytes);
        const uint64_t od_va = os_va + align64(mat_bytes);
        const uint64_t eps_va = od_va + align64(mat_bytes);

        const bool up = sess.copy_h2d(x_va, x_phys.data(), (size_t) in_bytes) &&
                        sess.copy_h2d(xd_va, x_dense.data(), (size_t) mat_bytes) &&
                        sess.copy_h2d(eps_va, &c.eps, sizeof(c.eps));
        if (!up) {
            printf("[RMS STRIDED FAIL] %s operand upload\n", c.tag);
            return 1;
        }

        // Launch A: the strided body, index space {ne1, ne2, 1}, element
        // strides {1, s1, s2} on a dense output view {K, ne1, ne2}.
        gaudi_launch_desc d = {};
        d.kernel_name    = "ggml_rms_norm_f32_strided";
        d.index_space[0] = c.ne1;
        d.index_space[1] = c.ne2;
        d.index_space[2] = 1;
        d.tensors[0]     = { x_va, { c.k, c.ne1, c.ne2, 0, 0 }, 4, { 1, c.s1, c.s2, 0, 0 } };
        d.tensors[1]     = { eps_va, { 1, 0, 0, 0, 0 }, 4, {} };
        d.tensors[2]     = { os_va, { c.k, c.ne1, c.ne2, 0, 0 }, 4, {} };
        d.n_inputs       = 2;
        d.n_outputs      = 1;
        if (l->launch(d) != 0 || l->synchronize() != 0) {
            printf("[RMS STRIDED FAIL] %s strided launch (needs rms_norm_f32_strided_gaudi2.o "
                   "in $GGML_GAUDI_KERNEL_PATH/ or ./kernels)\n", c.tag);
            return 1;
        }

        // Launch B: the dense twin's one-axis body over the same logical rows,
        // rows flattened t-major (row = t*ne1 + h), which is the strided body's
        // dense output order.
        gaudi_launch_desc dd = {};
        dd.kernel_name    = "ggml_rms_norm_f32";
        dd.index_space[0] = (uint32_t) rows;
        dd.tensors[0]     = { xd_va, { c.k, (uint32_t) rows, 0, 0, 0 }, 4, {} };
        dd.tensors[1]     = { eps_va, { 1, 0, 0, 0, 0 }, 4, {} };
        dd.tensors[2]     = { od_va, { c.k, (uint32_t) rows, 0, 0, 0 }, 4, {} };
        dd.n_inputs       = 2;
        dd.n_outputs      = 1;
        if (l->launch(dd) != 0 || l->synchronize() != 0) {
            printf("[RMS STRIDED FAIL] %s dense launch\n", c.tag);
            return 1;
        }

        const bool down = sess.copy_d2h(out_s.data(), os_va, (size_t) mat_bytes) &&
                          sess.copy_d2h(out_d.data(), od_va, (size_t) mat_bytes);
        if (!down) {
            printf("[RMS STRIDED FAIL] %s result download\n", c.tag);
            return 1;
        }
        hlthunk_memory_unmap(fd, va);
        hlthunk_device_memory_free(fd, h_mem);

        // bitwise compare (bits, not values: the twins must agree exactly),
        // naming the first 8 differing (t,h,i) cells
        uint32_t diff_cells = 0;
        uint32_t shown      = 0;
        for (uint32_t t = 0; t < c.ne2; t++) {
            for (uint32_t h = 0; h < c.ne1; h++) {
                const size_t base = ((size_t) t * c.ne1 + h) * c.k;
                for (uint32_t i = 0; i < c.k; i++) {
                    uint32_t bs = 0, bd = 0;
                    memcpy(&bs, &out_s[base + i], sizeof(bs));
                    memcpy(&bd, &out_d[base + i], sizeof(bd));
                    if (bs != bd) {
                        if (shown < 8) {
                            printf("  case %s cell (t=%u h=%u i=%u): strided=%.9g dense=%.9g\n",
                                   c.tag, t, h, i, (double) out_s[base + i], (double) out_d[base + i]);
                            shown++;
                        }
                        diff_cells++;
                    }
                }
            }
        }
        const bool eq = diff_cells == 0;
        if (eq) {
            bitwise_eq++;
        }

        // fp64 reference from the physical buffer
        double max_rel = 0.0;
        for (uint32_t t = 0; t < c.ne2; t++) {
            for (uint32_t h = 0; h < c.ne1; h++) {
                const size_t base = ((size_t) t * c.ne1 + h) * c.k;
                for (uint32_t i = 0; i < c.k; i++) {
                    const double want = ref[base + i];
                    const double got  = (double) out_s[base + i];
                    const double den  = std::fabs(want) > 1e-30 ? std::fabs(want) : 1e-30;
                    const double rel  = std::fabs(got - want) / den;
                    if (rel > max_rel) {
                        max_rel = rel;
                    }
                }
            }
        }
        if (max_rel > worst_rel) {
            worst_rel = max_rel;
        }
        sentinel_total += sentinel_cells;

        printf("[RMS STRIDED] case %s K=%u ne1=%u ne2=%u bitwise=%s sentinel_cells=%u max_rel_err=%.6e\n",
               c.tag, c.k, c.ne1, c.ne2, eq ? "EQ" : "DIFF", sentinel_cells, max_rel);
    }

    const bool eq_ok   = bitwise_eq == 3;
    const bool sent_ok = sentinel_total == 0;
    const bool rel_ok  = worst_rel <= 1.0e-6;
    if (!eq_ok) {
        printf("[RMS STRIDED] FAIL leg: bitwise (%u/3 cases equal)\n", bitwise_eq);
    }
    if (!sent_ok) {
        printf("[RMS STRIDED] FAIL leg: sentinel (%llu output cells derived from a sentinel hole)\n",
               (unsigned long long) sentinel_total);
    }
    if (!rel_ok) {
        printf("[RMS STRIDED] FAIL leg: fp64 reference (max rel err %.6e > 1e-6)\n", worst_rel);
    }
    const bool pass = eq_ok && sent_ok && rel_ok;
    printf("[RMS STRIDED] gate: bitwise %u/3, sentinel_cells %llu, worst max_rel_err %.6e -> %s\n",
           bitwise_eq, (unsigned long long) sentinel_total, worst_rel, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ⓝ dequant_perf — h570: the q4_K (or Q8_0) -> f16 pass rate at 17408x5120, in
// the MME B-operand layout ({N,K}, dim0 = N fastest). Model-free: the planes are
// staged deterministically (the pass is elementwise, so the rate is
// data-independent), and the output is read back once and checked against a
// double reference of the SAME staged bytes (proof the kernel dequantizes, not
// just moves bytes). Warmup then GAUDI_DQ_RUNS timed launches, median us and the
// byte rate over in+out. Card-only.
//
//   GAUDI_DQ_N       rows (default 17408; multiple of 256)
//   GAUDI_DQ_K       contraction (default 5120; multiple of 32)
//   GAUDI_DQ_FMT     q4k (default) | q8
//   GAUDI_DQ_RUNS    timed launches (default 20)
//   GAUDI_DQ_WARMUP  warmup launches (default 3)
int rung_dequant_perf() {
    const uint32_t N    = gemv_env_u32("GAUDI_DQ_N", 17408);
    const uint32_t K    = gemv_env_u32("GAUDI_DQ_K", 5120);
    const uint32_t runs = gemv_env_u32("GAUDI_DQ_RUNS", 20);
    const uint32_t warm = gemv_env_u32("GAUDI_DQ_WARMUP", 3);
    const char *   fmt  = getenv("GAUDI_DQ_FMT");
    const bool     q8   = (fmt != nullptr && strcmp(fmt, "q8") == 0);
    if (N == 0 || K == 0 || N % 256 != 0 || K % 32 != 0 || runs == 0) {
        printf("[DQ FAIL] need N%%256==0 K%%32==0 runs>0 (N=%u K=%u runs=%u)\n", N, K, runs);
        return 1;
    }
    const uint32_t B = K / 32;
    const size_t   wq_bytes  = q8 ? (size_t) K * N : (size_t) (K / 2) * N;
    const size_t   wd_bytes  = (size_t) N * B * 2;
    const size_t   wm_bytes  = q8 ? 0 : (size_t) N * B * 2;
    const size_t   out_bytes = (size_t) N * K * 2;

    const int fd = open_device_retry();
    if (fd < 0) { printf("[DQ FAIL] open\n"); return 1; }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) { printf("[DQ FAIL] session\n"); hlthunk_close(fd); return 1; }

    uint64_t wq_va = 0, wd_va = 0, wm_va = 0, out_va = 0;
    {
        const uint64_t sizes[4] = { wq_bytes, wd_bytes, wm_bytes ? wm_bytes : 64, out_bytes };
        uint64_t *     vas[4]   = { &wq_va, &wd_va, &wm_va, &out_va };
        for (int i = 0; i < 4; i++) {
            const uint64_t h = hlthunk_device_memory_alloc(fd, sizes[i], 0, true, false);
            *vas[i]          = h != 0 ? hlthunk_device_memory_map(fd, h, 0) : 0;
            if (*vas[i] == 0) { printf("[DQ FAIL] alloc %d\n", i); hlthunk_close(fd); return 1; }
        }
    }

    // deterministic planes; the reference below reads these exact bytes back
    std::vector<uint8_t> wq(wq_bytes);
    for (size_t i = 0; i < wq_bytes; i++) wq[i] = (uint8_t) ((i * 37u + 11u) & 0xFFu);
    std::vector<uint16_t> wd((size_t) N * B);
    for (size_t i = 0; i < wd.size(); i++) wd[i] = ggml_fp32_to_fp16(0.0625f * (float) ((i % 13) + 1));
    std::vector<uint16_t> wm(q8 ? 0 : (size_t) N * B);
    for (size_t i = 0; i < wm.size(); i++) wm[i] = ggml_fp32_to_fp16(0.03125f * (float) ((i % 7) + 1));

    if (!sess.copy_h2d_direct(wq_va, wq.data(), wq_bytes) ||
        !sess.copy_h2d_direct(wd_va, wd.data(), wd_bytes) ||
        (wm_bytes != 0 && !sess.copy_h2d_direct(wm_va, wm.data(), wm_bytes))) {
        printf("[DQ FAIL] staging\n");
        hlthunk_close(fd);
        return 1;
    }

    launcher * l = create_hlthunk_launcher(fd);
    if (l == nullptr) { printf("[DQ FAIL] launcher\n"); hlthunk_close(fd); return 1; }

    gaudi_launch_desc d = {};
    d.kernel_name    = q8 ? "dequant_pass_q8" : "dequant_pass";
    d.index_space[0] = N / 256;
    d.index_space[1] = B;
    uint32_t nt = 0;
    d.tensors[nt++] = { wq_va, { (uint32_t) wq_bytes, 0, 0, 0, 0 }, 1, {} };
    d.tensors[nt++] = { wd_va, { N, B, 0, 0, 0 }, 2, {} };   // FCD: dim0 (N) fastest
    if (!q8) d.tensors[nt++] = { wm_va, { N, B, 0, 0, 0 }, 2, {} };
    d.tensors[nt++] = { out_va, { N, K, 0, 0, 0 }, 2, {} };  // FCD {N,K}: out[r,k] at r + k*N
    d.n_inputs  = q8 ? 2u : 3u;
    d.n_outputs = 1;

    for (uint32_t i = 0; i < warm; i++) {
        if (l->launch(d) != 0) { printf("[DQ FAIL] warmup %u\n", i); delete l; hlthunk_close(fd); return 1; }
    }

    // ---- correctness: read the whole output once, check a row/k sample ------
    // A bad value does NOT void the rate: the pass reads and writes the same
    // addresses (the byte traffic and instruction count are value-independent),
    // so the timing below still measures the pass. A bad value is reported as
    // VALUES-FAIL and the arm completes.
    bool values_ok = true;
    {
        std::vector<uint16_t> got((size_t) N * K, 0);
        if (!sram_read(fd, sess, out_va, got.data(), out_bytes)) {
            printf("[DQ FAIL] readback\n"); delete l; hlthunk_close(fd); return 1;
        }
        auto ref_of = [&](uint32_t r, uint32_t k) -> double {
            const uint32_t s = k / 32;
            const double   sd = ggml_fp16_to_fp32((ggml_fp16_t) wd[(size_t) s * N + r]);
            if (q8) {
                const int8_t q = (int8_t) wq[(size_t) k * N + r];
                return sd * (double) q;
            }
            const uint32_t within = k % 32;
            const uint32_t j      = within < 16 ? within : within - 16;
            const uint8_t  byte   = wq[(size_t) (s * 16 + j) * N + r];
            const int      q      = within < 16 ? (byte & 0xF) : ((byte >> 4) & 0xF);
            const double   md = ggml_fp16_to_fp32((ggml_fp16_t) wm[(size_t) s * N + r]);
            return sd * (double) q - md;
        };
        const uint32_t rows[] = { 0, 1, 127, 128, 255, 256, N - 1 };
        uint64_t       checked = 0, bad = 0;
        for (uint32_t r : rows) {
            uint64_t rbad = 0;
            for (uint32_t k = 0; k < K; k++) {
                const float want = ggml_fp16_to_fp32((ggml_fp16_t) ggml_fp32_to_fp16((float) ref_of(r, k)));
                const float have = ggml_fp16_to_fp32((ggml_fp16_t) got[(size_t) k * N + r]);
                const float tol  = 2e-3f * fabsf(want) + 1e-3f;
                checked++;
                if (fabsf(have - want) > tol) { bad++; rbad++; }
            }
            printf("  row %u: %llu/%u bad\n", r, (unsigned long long) rbad, K);
        }
        // locate the row where the kernel actually wrote (r=1,k=0): search the
        // 256-row block for the cell holding the reference value
        for (uint32_t r : { 1u, 127u, 128u, 255u, N - 1 }) {
            const uint32_t k   = 0;
            const uint16_t want16 = ggml_fp32_to_fp16((float) ref_of(r, k));
            const size_t   base   = (size_t) k * N + (r & ~255u);
            int            found  = -1;
            for (uint32_t j = 0; j < 256; j++) {
                if (got[base + j] == want16) { found = (int) j; break; }
            }
            printf("  r=%u k=0: want cell %d in its 256 block, got[%zu]=%.6g\n", r, found,
                   base + r, ggml_fp16_to_fp32((ggml_fp16_t) got[base + r]));
        }
        printf("[DQ %s] spot-check: %llu cells over %zu rows, %llu bad\n", bad == 0 ? "PASS" : "FAIL",
               (unsigned long long) checked, sizeof(rows) / sizeof(rows[0]), (unsigned long long) bad);
        values_ok = (bad == 0);
    }

    timing::get().reset();
    std::vector<double> us(runs);
    for (uint32_t i = 0; i < runs; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = l->launch(d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) { printf("[DQ FAIL] timed launch %u\n", i); delete l; hlthunk_close(fd); return 1; }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    const double med       = us[us.size() / 2];
    const double in_bytes  = (double) (wq_bytes + wd_bytes + wm_bytes);
    const double tot_bytes = in_bytes + (double) out_bytes;
    const double gbps      = tot_bytes / (med * 1e-6) / 1e9;
    const double gbps_in   = in_bytes / (med * 1e-6) / 1e9;
    printf("[DQ PERF] fmt=%s N=%u K=%u: median %.1f us/run (min %.1f max %.1f)\n",
           q8 ? "q8" : "q4k", N, K, med, us.front(), us.back());
    printf("[DQ PERF] in %.2f MiB, out %.2f MiB, total %.2f MiB -> %.1f GB/s (in-only %.1f GB/s)"
           " | GEMM 346.2 us for reference\n",
           in_bytes / (1024.0 * 1024.0), (double) out_bytes / (1024.0 * 1024.0),
           tot_bytes / (1024.0 * 1024.0), gbps, gbps_in);
    l->debug_dump();
    delete l;
    hlthunk_close(fd);
    printf("[DQ %s]\n", values_ok ? "PASS" : "VALUES-FAIL");
    return 0;
}

void usage() {
    printf("gaudi-bringup - H3/H4 card bring-up ladder (one rung per invocation)\nusage: gaudi-bringup <rung> [--timeout-us N] [--qid N] [--submit sched|legacy|stream]\n                    [--dump] [--fw-dir <engines_fw>] [--stub <path>]\n\nrungs:\n  smoke | load_and_exe | tcl_readback | add_launch | sob_chain | full\n                  H3 ladder (rungs 1-5); 'full' runs all of them\n  sob_fence0       S26: monitor payload+config+arm (action = write 1 to fence0)\n                  + packet_fence, with a cross-queue SOB as the producer;\n                  GAUDI_S26_NOINC=1 drops the producer as the control;\n                  GAUDI_S26_QID_X/Y pick the waiting queue (the fence id, the\n                  QMAN and the SM all derive from it), GAUDI_S26_FENCE_DEC=0\n                  leaves the counter standing as the proof, and\n                  GAUDI_S26_PROD_DELAY_US holds the producer back (the gate\n                  tracks it). GAUDI_S26_LBWPROBE=1 is the no-fence control:\n                  monitor A's action writes GAUDI_S26_TARGET (fence | an SOB),\n                  monitor B observes, and a fence target is read back through\n                  GAUDI_HL_DEBUG_OP_READBLOCK\n  so_signal        S26 carrier publish: does the engine add 1 to its descriptor\n                  sync object when a launch retires? (control launch with\n                  desc.so.message = 0, then 0x80000001, SOB read back through\n                  GAUDI_HL_DEBUG_OP_READBLOCK). GAUDI_SOSIG_STORE=1 adds the\n                  kernel-store arm, which is measured not to reach the SM\n  sob_monitor_gate  h46: arm a monitor on SOB==1, then launch in two orders\n                  (increment before / after the launch); asks whether any\n                  CP-side arm->stall->launch form exists (S24 dependency)\n  arc_queue       sched-ARC DCCM queue probe (informational)\n  scal_stream     scal-ccb transport: DCCM snapshot, heartbeat, ring\n  sram_cb         SRAM command buffer on a TPC queue (the HCK launch form)\n  tpc_launch      TPC descriptor launch: our kernel via qm_tensor_0 + execute\n  gemv_probe      GEMV descriptor probe: K/N/kernel from env, device vs CPU\n  gemv_perf       H4 Phase 0 perf rung: chrono the real launcher, median\n                  us/run + GB/s + GFLOPS (T1); gemv_stream = per-TPC\n                  streaming ceiling probe (T2)\n  gemv_bias_perf  h486: the bias-epilogue price, model-free. The shipped\n                  (gemv_q4_0_zp + add_f32) chain vs the fused gemv_q4_0_bias\n                  at (m=48, k=5120), 2 blocks per arm with the order reversed;\n                  bitwise exactness + a CPU reference; exit 2 = measured but\n                  under the 15 % separation gate. GAUDI_GEMV_K/N (5120/48),\n                  GAUDI_GEMV_RUNS (30), GAUDI_GEMV_WARMUP (5). Card-only\n  dequant_perf    h570: the q4_K (or GAUDI_DQ_FMT=q8) -> f16 pass rate model-free\n                  at GAUDI_DQ_N x GAUDI_DQ_K (17408x5120), output in the MME\n                  {N,K} operand layout; median us + GB/s over in+out; a double\n                  reference of the staged planes gates the number. Card-only\n  mme_chain       h572: the TPC->MME two-CS control. A TPC probe body (mme_chain,\n                  loaded by name) fills the MME's B tile with 2.0; the h289 GEMM\n                  (A=3.0) reads it. C = 1536 (B=2.0) vs -768 (B=-1 sentinel)\n                  tells which buffer the engine read. The one-submit chain is not\n                  expressible on gaudi_raw_dispatch (one engine group / static\n                  desc; no second-group field). GAUDI_CHAIN_ARM=control|stale.\n                  Card-only.\n  tpc_replay      the captured HCK program verbatim (mechanism check)\n  eml_probe       reachability of the EML tensor-descriptor window\n  bmon_probe      h86/T20: HL_DEBUG_OP_BMON on a TPC EML bus monitor over the\n                  stream_load plane. GAUDI_BMON_WIN/_MASK are the window and\n                  mask (default: the plane's VA / ~0), GAUDI_BMON_REG the\n                  instance, GAUDI_BMON_BWWIN/_WINCAP/_ID/_CTRL the rest,\n                  GAUDI_BMON_RUNS the launches (default 100); GAUDI_BMON_CFG_BASE\n                  opts into a READBLOCK dump of the block's registers. Prints the\n                  wall-time byte rate; the ioctl has no counter readback on 1.24.x\n  spmu_probe      h86/T20: HL_DEBUG_OP_SPMU on the same stimulus — an idle\n                  sample then a running sample of up to 6 event counters plus\n                  the overflow flag and the 64-bit cycle count.\n                  GAUDI_SPMU_REG/_EV0.._EV2/_EVENTS_N/_PMTRC/_TRC_CTRL/_TRC_EN,\n                  GAUDI_SPMU_RUNS (default 100)\n  q4t_perrow      h328: the blk128 prefill probe (gemv_q4_0_lanes_tok_blk128probe)\n                  launched directly at GAUDI_PERROW_ROWS (default 512,1024),\n                  n_tok=4 k=256, one TPC; prints per-row row/first_bad_col/\n                  got/want, the body-vs-reference plane byte and scale row of\n                  the first bad row, and six C++ body models at that row.\n                  GAUDI_PERROW_DRY=1 runs the C++ models only (no card);\n                  GAUDI_PERROW_NTOK=n_tok (1..8, default 4) restages and\n                  launches the same rows at that column count, so the launch\n                  grid is (n_pad/512)*n_tok (n_tok=1 isolates row 128's rb=0\n                  item to one 512-row block with no sibling item);\n                  GAUDI_PERROW_KERNEL overrides the ELF name. Card-only\n  gemv_perrow       h390: the f32 GEMV block form's PER-ROW card diff. Stages\n                  the production descriptor (x {K,n_tok} | w {K,N} | out\n                  {N,n_tok} f32, grid ceil(N/R) x n_tok, one TPC part) for\n                  GAUDI_PERROW_KERNEL (default gemv_f32_r8; R from the _rN\n                  suffix, ggml_ prefix optional; r2/r4/r8/r16) and compares\n                  every output row against a double reference of the same\n                  operands: bad-row count, first bad row, max diff, the\n                  per-128-row block map. GAUDI_PERROW_K (5120),\n                  GAUDI_PERROW_N (17408), GAUDI_PERROW_NTOK (1);\n                  GAUDI_PERROW_DRY=1 is the CPU comparator self-check (no\n                  card, no ELF). Card-only. Exit 2 = a bad row.\n  m6_dccm          h233: READBLOCK the four dcore0 TPC QMAN DCCM windows\n                  (qid 20/24/28/32, bases 0x4000000..0x4030000) at\n                  +0x1480..+0x14c0, 17 dwords each; aborts on the first rc != 0\n                  (never read the alias 0x1000007FFCA01490 — it reset the card)\n                  h236 adds two controls: a positive control (one signal_gaudi2\n                  launch, SOB 0x1000007FFC7006D8 read 0x0 -> 0x1) and a full\n                  0x8000 scan of each block in 4 KB READBLOCK chunks (8\n                  ioctls/block) printing every non-zero dword + a per-block count.\n                  GAUDI_M6_CONTEXT=raw (default) is that read-only arm;\n                  GAUDI_M6_CONTEXT=launcher puts the same fd through the real\n                  launch path (gaudi_session_for_fd + create_hlthunk_launcher +\n                  one waited-for ggml_stream_load launch) before the same\n                  positive control and scan. Two sequential invocations — one\n                  fd/context per process. h241 adds GAUDI_M6_WINDOW=low|qman|both\n                  (qman scans +0xA000..+0x10000); h244 adds GAUDI_M6_BLOCK=tpc|mme\n                  (mme scans the dcore0 MME QMAN ARC31 window, which also carries\n                  MME_CTRL_LO at +0xB000).\n  qman_reset      H4 M1: halt a core + scal's resetQMANs() program\n  fw_image        H4 M2: parse the production FW images (host-only)\n  fw_load         H4 M2: halt + load the DCCM sections, verify readback\n  fw_hbm          H4 M3a: HBM pool + image slots, verify readback\n  fw_config_eng   H4 M3b: one core's config program + RUN + handshake\n  fw_sm_config    H4 M4/1: SM environment, actively verified (monitor ->\n                  SOB -> CQ counter) on a dcore with a reachable SM\n  fw_bringup      H4 M4/2: the whole init in one process, step-selected\n  host_map        P1a: map host memory into the device MMU, run add_f32 with host operands, time map/unmap and the host-read rate\n  poll_gate       h216/S12: host->TPC mailbox wake probe. One host page is hlthunk-mapped as the poll ELF's `flag` operand; the descriptor's sync object is a dcore SM SOB (the engine's retire signal, so_signal). The control arm launches with the flag pre-set (the launch floor); the wake arm stores 1 from the host and times the SOB. GAUDI_TPC_TEXT is the ELF path; GAUDI_POLL_ARM=both|control|wake, and _DELAY_US, _TIMEOUT_US, _RELEASE_US, _REPS, _OUT_DRAM, _SOB. Card-only.\n  s11_order       S11: a multi-chunk CS (add/wait chunks), launcher SO form\n                  vs the raw probe form; timing tells whether the engine\n                  barrier holds the next chunk (see the rung comment)\n  gdn_probe       GATED_DELTA_NET through the production descriptor vs a\n                  double-precision CPU recurrence (shape/state carrier);\n                  a multi-token recurrence is GAUDI_GDN_NT=<tokens>\n                  GAUDI_GDN_STEPS=1 (h206: STEPS>1 with NT==1 reuses the\n                  per-(head,token) gates and the reference diverges)\n  rms_strided_probe  h196: the strided RMS_NORM descriptor ({ne1, ne2} index\n                  space + element strides {1, nb1/4, nb2/4}) against its dense\n                  twin on the same logical data, over the sim's three views\n                  (delta q/k conv, attn Q, both-gapped alias). PASS = 3/3\n                  bitwise equal, 0 sentinel-derived cells, fp64 rel err <= 1e-6.\n                  Card-only (fails on the stub/mock; a CPU twin proves nothing)\n  mme_hello_mul   h48/M6: one MME descriptor + command pair on qid 16 with the\n                  engine ARC FW absent: step 1 a nullDesc command (does it\n                  retire?), step 2 the G2 GEMM template with A=3.0/B=2.0\n                  (every C = 1536.0) read back against a hand reference;\n                  GAUDI_MME_ARM=1 runs M8 arm 1: step 2's CB plus one fence-0\n                  increment immediate (PACKET_WAIT cycles=0 inc=1), no barrier\n                  and no PACKET_FENCE (retires / fence / output in one run);\n                  GAUDI_MME_ARM=2 runs M8 arm 2: the same CB as a scheduler\n                  ECB list through the scal CCB stream (qid 16 -> ARC31 ->\n                  SCHED_GROUP_MME_COMPUTE); prints the FW state and the\n                  28-byte ring program; inert without an in-process scal init.\n                  GAUDI_MME_CHAIN=1 runs that scal init on the same fd and\n                  process first (arm 2 forced), submits unchanged, and tears it\n                  down after the submit\n  raw_dispatch    h292 card-free mock gate: the h289 768-B GEMM CB carried by\n                  launcher::launch as the raw form on a MUL_MAT-shaped\n                  descriptor; the mock prints engine group / qid / target /\n                  static-desc size+offset / cb md5, plus the TPC control dump\n                  with the seam off and on (must be identical)\n  mme_mulmat      h597: the backend MME seam\'s first GEMM, model-free: the\n                  generator\'s `abt` pair, bound operands, two 768-B QMAN\n                  CBs, the two-chunk ssc=1 carrier, completion read on the\n                  descriptor\'s sync object. GAUDI_MMEMAT_ARM=map|num|eng0,\n                  GAUDI_MMEMAT_M/N/K (num/eng0 default 512x5120x5120);\n                  GGML_GAUDI_MME_ENG1=0 is the both-engines control. Card-only\n  raw_mme         h292 card arm: scal_init (libscal, loaded from\n                  /mnt/build_gaudi) on our own fd, then the same 768-B CB\n                  submitted through the backend's raw entry point to group 0\n                  (qid 16, target 5); reads the GEMM result back with\n                  HL_DEBUG_OP_READBLOCK and compares it element-wise. No libscal\n                  stream is on the dispatch path. Any pre-dispatch failure says\n                  \"no submit made\"\n  mme_scal_carrier  h627: the carrier port. The SAME generator `abt` pair and\n                  operands as mme_mulmat, carried the way the only MME program\n                  that ever retired is carried (§11.104.1 / h402_c_fp16_probe):\n                  scal_init on this fd, buffers from scal's own pools, PDMA\n                  staging with signal_to_cg on compute0, the 80-B E1 program\n                  (2-base recipe, alloc(0,1,5), V3 ssc=1/eng_offset=1,\n                  dispatch barrier, FENCE_INC, release-only barrier),\n                  scal_completion_group_wait. Prints the CB's four base dwords\n                  read back (§11.120's discriminator) before any launch and the\n                  MME_CTRL/CMD + QMAN witnesses after. GAUDI_MMEMAT_M/N/K\n                  (default 512x5120x5120). Needs a >200 MB scal pool for the\n                  default shape: SCAL_CFG_OVERRIDE_PATH=docker-gaudi/\n                  scal_patch_256.json. Card-only\n  mme_scal_hlthunk_probe  h628 item 0: the ONE assumption the MME port rests on.\n                  scal_init on the launcher's own fd, get compute0 + pdma_rx0,\n                  allocate ONE buffer through the launcher's own allocator\n                  (launcher::scratch -> hlthunk_device_memory_alloc + map, the\n                  same pair the backend's ggml buffer uses), PDMA-publish a\n                  known pattern into it on compute0, wait ONE completion credit,\n                  PDMA d2h it back over pdma_rx0, and compare byte-for-byte.\n                  NO MME, NO ECB list: it only asks whether a scal-owned stream\n                  can publish into an hlthunk allocation. GAUDI_H628_BYTES\n                  (default 1 MiB), GAUDI_H628_SETTLE_MS, GAUDI_H628_NODESTROY.\n                  Card-only\n  h637_scal_arena  h637: the scal-owned operand arena's two gates, model-free.\n                  GAUDI_H637_ARM=ceiling|fill|edma. ceiling: the pool allocation\n                  ladder from hbm_shared and global_hbm (largest ok + failure\n                  rc). fill: PDMA h2d + d2d into a scal-pool buffer at 4/64/1024\n                  MiB-traffic. edma: SCHED_GROUP_EDMA_COMPUTE d2d (its own\n                  process). GB/s = payload/time. Needs SCAL_CFG_OVERRIDE_PATH=\n                  scal_patch_256.json. Card-only\ncard knobs (env):\n  GAUDI_FW_STEPS    fw_bringup bitmask: 1 halt, 2 sm, 4 sched, 8 sched-hb,\n                    16 nop-kernel, 32 engine, 64 activate (default 0x7f)\n  GAUDI_FW_SCHED_ARC scheduler ARC to bring up (default 1 = scaleout_recv)\n  GAUDI_FW_SCHED_CFG 1 = use the ported config fill instead of scal's blob\n  GAUDI_FW_SCHED_NO_TAIL 1 = skip arc 1's captured head/dup tail\n  GAUDI_FW_SM_REPLAY 0 = skip scal's captured monitor replay\n  GAUDI_FW_SM_SNAP 1 = dump armed monitors right after RUN\n  GAUDI_FW_SM_DUMP <dir> = dump dcore0-3 SM OBJS blocks just before RUN\n  GAUDI_FW_SM_DUMP_GLBL 1 = also dump dcore1 GLBL (FATAL: privileged read)\n  GAUDI_FW_CTX_MAP 0 = skip mapping scal's context block set before RUN\n  GAUDI_FW_SCHED_ALL 0 = single scheduler; GAUDI_FW_SCHED_MME 1 = include the MME slaves\n  GAUDI_FW_NOP     1 = load the synthesized TPC NOP kernel\n  GAUDI_FW_NOP_FIELD  config dword to patch with the kernel address (0x14)\n  GAUDI_M3B_CORE    engine core: 6 (TPC0), 12 (TPC dcore1), 41 (PDMA0),\n                    31/32 (the MME QMAN ARCs; 31 is the only real MME here)\n  GAUDI_SM_DCORE / GAUDI_SM_QID  fw_sm_config target (default 3 / 132)\n  GAUDI_GEMV_K/N    gemv_probe shape (default 256/16; N=1 vs N=4 = H1 test)\n  GAUDI_GEMV_KERNEL gemv_probe/perf kernel: gemv_f32 | gemv_row | gemv_kdim |\n                    gemv_stream (perf: full-row stream, no reduce) |\n                    gemv_f32_r{2,4,8,16} (perf: block GEMV; GGML_GAUDI_TPC_ROWS\n                    picks the variant when KERNEL is unset)\n  GAUDI_GEMV_RUNS/WARMUP gemv_perf timed/warmup runs (default 30/5)\n  GAUDI_MME_ARM     0 = step 2 as built (default); 1 = M8 arm 1: append the\n                    QMAN fence-0 increment packet (PACKET_WAIT cycles=0 inc=1);\n                    2 = M8 arm 2: the same CB as a scal-CCB ECB list\n  GAUDI_MME_CHAIN   1 = run the scal init on this fd before the arm-2 submit\n                    (forces arm 2; an explicit GAUDI_MME_ARM other than 2 is\n                    rejected), print the FW state before/after init and after\n                    the submit, and run the init teardown after the submit;\n                    default off (the rung is then byte-identical to before)\n  GAUDI_MME_WAIT1_MS / GAUDI_MME_WAIT2_MS  mme_hello_mul per-step SOB poll\n                    budget (default 200 / 1000)\n  GAUDI_MME_DT      8 = fp16 (default), 9 = bf16 (mme_hello_mul operands)\n  GAUDI_SUBMIT      sched | legacy | stream (H4 rungs force legacy)\n\nCard runbook: DKMS loaded, hl-smi shows the card, /dev/accel/* present;\none diagnostic state per run; recovery = hard_reset + ~60 s (see README).\nStub mode (CI): GGML_GAUDI_FAKE=<stub.so> (or --stub <path>); rungs validate\njournal structure and the stepped FW model.");
}

} // namespace

int main(int argc, char ** argv) {
    // card triage: the driver SIGKILLs the process on a device fault, which
    // would drop block-buffered rung output — keep the log line-buffered
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        usage();
        return 2;
    }
    std::string rung = argv[1];
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--timeout-us") == 0 && i + 1 < argc) {
            g_timeout_us = strtoull(argv[++i], nullptr, 0);
        } else if (strcmp(argv[i], "--qid") == 0 && i + 1 < argc) {
            g_qid_override = (uint32_t) strtoul(argv[++i], nullptr, 0);
        } else if (strcmp(argv[i], "--submit") == 0 && i + 1 < argc) {
            // transport override (same knob as the GAUDI_SUBMIT env): sched
            // (default) or legacy
            if (strcmp(argv[i + 1], "sched") == 0 || strcmp(argv[i + 1], "sched-arc") == 0) {
                unsetenv("GAUDI_SUBMIT");
            } else {
                setenv("GAUDI_SUBMIT", argv[i + 1], 1);
            }
            i++;
        } else if (strcmp(argv[i], "--dump") == 0) {
            g_dump = true;
        } else if (strcmp(argv[i], "--fw-dir") == 0 && i + 1 < argc) {
            g_fw_dir = argv[++i];
        } else if (strcmp(argv[i], "--stub") == 0 && i + 1 < argc) {
            setenv("GGML_GAUDI_FAKE", argv[++i], 1);
        } else {
            usage();
            return 2;
        }
    }

    // load the library before any rung touches it (env is set above)
    if (!gaudi_hlthunk_load()) {
        printf("FAIL: no hlthunk library (real device host, or --stub <path>)\n");
        return 1;
    }

    int rc = 1;
    if (rung == "smoke") {
        rc = rung_smoke();
    } else if (rung == "load_and_exe") {
        rc = rung_load_and_exe();
    } else if (rung == "tcl_readback") {
        rc = rung_tcl_readback();
    } else if (rung == "add_launch") {
        rc = rung_add_launch();
    } else if (rung == "rms_strided_probe") {
        rc = rung_rms_strided_probe();
    } else if (rung == "sob_chain") {
        rc = rung_sob_chain();
    } else if (rung == "sob_fence0") {
        rc = rung_sob_fence0();
    } else if (rung == "signal_wait") {
        rc = rung_signal_wait();
    } else if (rung == "fence_cycle") {
        rc = rung_fence_cycle();
    } else if (rung == "fence_multi") {
        rc = rung_fence_multi();
    } else if (rung == "so_read") {
        rc = rung_so_read();
    } else if (rung == "so_signal") {
        rc = rung_so_signal();
    } else if (rung == "sob_monitor_gate") {
        rc = rung_sob_monitor_gate();
    } else if (rung == "arc_queue") {
        rc = rung_arc_queue();
    } else if (rung == "scal_stream") {
        rc = rung_scal_stream();
    } else if (rung == "sram_cb") {
        rc = rung_sram_cb();
    } else if (rung == "tpc_launch") {
        rc = rung_tpc_launch();
    } else if (rung == "s11_order") {
        rc = rung_s11_order();
    } else if (rung == "gemv_probe") {
        rc = rung_gemv_probe();
    } else if (rung == "gemv_perf") {
        rc = rung_gemv_perf();
    } else if (rung == "gemv_bias_perf") {
        rc = rung_gemv_bias_perf();
    } else if (rung == "dequant_perf") {
        rc = rung_dequant_perf();
    } else if (rung == "stream_probe") {
        rc = rung_stream_probe();
    } else if (rung == "bmon_probe") {
        rc = rung_bmon_probe();
    } else if (rung == "spmu_probe") {
        rc = rung_spmu_probe();
    } else if (rung == "q4t_perrow") {
        rc = rung_q4t_perrow();
    } else if (rung == "gemv_perrow") {
        rc = rung_gemv_perrow();
    } else if (rung == "q8_perf") {
        rc = rung_q8_perf();
    } else if (rung == "q8_ab") {
        rc = rung_q8_ab();
    } else if (rung == "copy_ab") {
        rc = rung_copy_ab();
    } else if (rung == "quant_probe") {
        rc = rung_quant_probe();
    } else if (rung == "fattn_kv") {
        rc = rung_fattn_kv();
    } else if (rung == "gdn_probe") {
        rc = rung_gdn();
    } else if (rung == "pad_probe") {
        rc = rung_pad_probe();
    } else if (rung == "s4_probe") {
        rc = rung_s4_probe();
    } else if (rung == "x2_zp_probe") {
        rc = rung_x2_zp_probe();
    } else if (rung == "m6_dccm") {
        rc = rung_m6_dccm();
    } else if (rung == "imac_probe") {
        rc = rung_imac_probe();
    } else if (rung == "pdma_bw") {
        rc = rung_pdma_bw();
    } else if (rung == "tpc_replay") {
        rc = rung_tpc_replay();
    } else if (rung == "eml_probe") {
        rc = rung_eml_probe();
    } else if (rung == "qman_reset") {
        rc = rung_qman_reset();
    } else if (rung == "fw_image") {
        rc = rung_fw_image();
    } else if (rung == "fw_load") {
        rc = rung_fw_load();
    } else if (rung == "fw_hbm") {
        rc = rung_fw_hbm();
    } else if (rung == "fw_config_eng") {
        rc = rung_fw_config_eng();
    } else if (rung == "fw_sm_config") {
        rc = rung_fw_sm_config();
    } else if (rung == "fw_bringup") {
        rc = rung_fw_bringup();
    } else if (rung == "host_map") {
        rc = rung_host_map();
    } else if (rung == "poll_gate") {
        rc = rung_poll_gate();
    } else if (rung == "mme_hello_mul") {
        rc = rung_mme_hello_mul();
    } else if (rung == "raw_dispatch") {
        rc = rung_raw_dispatch();
    } else if (rung == "raw_mme") {
        rc = rung_raw_mme();
    } else if (rung == "mme_chain") {
        rc = rung_mme_chain();
    } else if (rung == "mme_mulmat") {
        rc = rung_mme_mulmat();
    } else if (rung == "mme_scal_carrier") {
        rc = rung_mme_scal_carrier();
    } else if (rung == "mme_scal_hlthunk_probe") {
        rc = rung_mme_scal_hlthunk_probe();
    } else if (rung == "h637_scal_arena") {
        rc = rung_h637_scal_arena();
    } else if (rung == "full") {
        rc = rung_smoke() | rung_load_and_exe() | rung_tcl_readback() | rung_add_launch() | rung_sob_chain();
    } else {
        usage();
        return 2;
    }

    printf(rc == 0 ? "gaudi-bringup: %s OK\n" : "gaudi-bringup: %s FAILED\n", rung.c_str());
    return rc;
}
