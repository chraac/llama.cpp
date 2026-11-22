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

// gaudi-hlthunk-session.cpp — per-fd command-submission session (H3 A5).
// GNU/Clang only like gaudi-cb.cpp: it builds packets via the cb builder.

#include "gaudi-hlthunk-session.h"

#include "gaudi-cb.h"
// h624/D11: complete type for the session-owned kernel cache member's
// destructor (std::unique_ptr<kernel_loader>).
#include "gaudi-kernel-loader.h"
#include "gaudi-scal-stream.h"
#include "gaudi-scal-operands.h"  // h746: scal_handle() for the scal-copy transport
#include "gaudi-sched-arc.h"
#include "gaudi-prof.h"
#include "gaudi-timing.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace ggml::gaudi {

// CS wait timeout (see the header): read once — a pass either fits or it does
// not, and expiring is already the anomalous path.
static uint64_t timeout_from_env(const char * name, uint64_t fallback_us) {
    if (const char * s = getenv(name); s != nullptr && s[0] != '\0') {
        const unsigned long long us = strtoull(s, nullptr, 0);
        if (us != 0) {
            return (uint64_t) us;
        }
    }
    return fallback_us;
}

uint64_t hlthunk_session::default_timeout_us() {
    static const uint64_t v = timeout_from_env("GGML_GAUDI_CS_TIMEOUT_US", (uint64_t) 5 * 1000 * 1000);
    return v;
}

uint64_t hlthunk_session::batch_timeout_us() {
    // a max-size batch pass is a chain of up to 256 chunks; 60 s is three
    // orders of magnitude over a decode pass and still 7x the 8 s pass that
    // tripped the generic timeout on 2026-10-30.
    static const uint64_t v = timeout_from_env("GGML_GAUDI_BATCH_TIMEOUT_US", (uint64_t) 60 * 1000 * 1000);
    return v;
}

// read per call so tests/scripts can flip it without restarting the process
submit_transport gaudi_submit_transport_from_env() {
    const char * t = getenv("GAUDI_SUBMIT");
    if (t != nullptr && strcmp(t, "legacy") == 0) {
        return submit_transport::legacy;
    }
    if (t != nullptr && strcmp(t, "stream") == 0) {
        return submit_transport::stream;  // rung-1 v3: scal ccb ring
    }
    if (t != nullptr && strcmp(t, "sched") == 0) {
        return submit_transport::sched_arc;  // rung-1 v2 envelope
    }
    // Default: the direct-CS path. Both envelope transports need scal/ZMQ
    // firmware on the device; the production card runs without it, and on a
    // fresh device the completion DB's init CB never completes (h3-oracle-notes
    // §24). GAUDI_SUBMIT=sched|stream still selects the envelope explicitly.
    return submit_transport::legacy;
}

// h624/D11: the session-owned kernel cache's deleter, defined here where
// kernel_loader is complete (the header only forward-declares it).
void kernel_loader_deleter::operator()(kernel_loader * p) const {
    delete p;
}

hlthunk_session::~hlthunk_session() {
    // the persistent copy CB is ours to release (one unmap, at teardown)
    free_cb(copy_cb_);
    // h612: no fd lookup here. The scal ring (`stream_`) is destroyed after
    // this body and releases its own SET_MODE hold into `debug_`, which is
    // declared before it and therefore still alive; `debug_`'s destructor
    // clears any residual hold. Looking the session up by fd would be unsafe
    // while the session cache is itself being destroyed.
}

bool hlthunk_session::attach(int fd) {
    if (fd < 0) {
        return false;
    }
    if (hlthunk_get_hw_ip_info(fd, &hw_ip_) != 0) {
        return false;
    }

    if (!gaudi_hlthunk_version_check() && getenv("GGML_GAUDI_STRICT_VERSION") != nullptr) {
        return false;
    }

    // copy channel: first user-owned PDMA channel, stream 0
    const uint64_t pdma_mask = hw_ip_.pdma_user_owned_ch_mask;
    uint32_t       pdma_ch   = 0;
    if (pdma_mask != 0) {
        for (uint32_t ch = 0; ch < 32; ch++) {
            if (pdma_mask & (1ull << ch)) {
                pdma_ch = ch;
                break;
            }
        }
    }
    copy_qid_ = gaudi2_pdma_qid(pdma_ch);

    // launch queue: first enabled TPC, stream 0 (GGML_GAUDI_TPC overrides —
    // the FW bring-up path runs on a dcore whose SM is reachable, dcore3)
    uint32_t tpc = 0;
    if (hw_ip_.tpc_enabled_mask_ext != 0) {
        for (uint32_t i = 0; i < GAUDI2_NUM_TPCS; i++) {
            if (hw_ip_.tpc_enabled_mask_ext & (1ull << i)) {
                tpc = i;
                break;
            }
        }
    }
    if (const char * v = getenv("GGML_GAUDI_TPC"); v != nullptr && v[0] != '\0') {
        const unsigned long n = strtoul(v, nullptr, 0);
        if (n < GAUDI2_NUM_TPCS) {
            tpc = (uint32_t) n;
        }
    }
    launch_qid_ = gaudi2_tpc_qid(tpc);

    // staging DMA packet size. The 64 KiB default comes from a 2026-10-27
    // observation that a 192 KiB single LinDma did not retire (§7); the packet
    // size field is 32-bit, so the cap may be conservative, and the host-mapped
    // staging image is PCIe-bound — fewer, larger packets may pay. The probe
    // knob is GGML_GAUDI_STAGE_CHUNK (bytes, 4 KiB..4 MiB).
    if (const char * v = getenv("GGML_GAUDI_STAGE_CHUNK"); v != nullptr && v[0] != '\0') {
        const unsigned long n = strtoul(v, nullptr, 0);
        if (n >= 0x1000 && n <= 0x400000) {
            stage_chunk_ = n;
        }
    }

    fd_ = fd;
    return true;
}

static void * cb_alloc_host(size_t bytes) {
    // 64B alignment per the oracle-notes CB model
#if defined(_WIN32)
    return _aligned_malloc(bytes, 64);
#else
    return std::aligned_alloc(64, (bytes + 63) & ~(size_t) 63);
#endif
}

static void cb_free_host(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

bool hlthunk_session::alloc_cb(cb_buffer & cb, size_t payload_bytes) {
    if (!ok()) {
        return false;
    }

    cb.capacity = ((payload_bytes + 4096) + 63) & ~(size_t) 63;  // + ARC-suffix headroom
    cb.host     = cb_alloc_host(cb.capacity);
    if (cb.host == nullptr) {
        return false;
    }
    memset(cb.host, 0, cb.capacity);

    cb.device_va = 0;
    {
        scoped_timing t(timing::get().host_map);
        cb.device_va = hlthunk_host_memory_map(fd_, cb.host, /*hint*/ 0, cb.capacity);
    }
    if (cb.device_va == 0) {
        cb_free_host(cb.host);
        cb.host = nullptr;
        return false;
    }
    return true;
}

void hlthunk_session::free_cb(cb_buffer & cb) {
    if (cb.device_va != 0 && ok()) {
        scoped_timing t(timing::get().unmap_cb);
        hlthunk_memory_unmap(fd_, cb.device_va);
    }
    if (cb.host != nullptr) {
        cb_free_host(cb.host);
    }
    cb = cb_buffer{};
}

uint64_t hlthunk_session::submit_legacy(const cb_buffer & cb, uint32_t payload_bytes, uint32_t qid) {
    hl_cs_chunk chunk{};
    chunk.cb_handle      = cb.device_va;  // user CB: the mapped device VA
    chunk.queue_index    = qid;
    chunk.cb_size        = payload_bytes;
    chunk.cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;

    hlthunk_cs_in  in{};
    hlthunk_cs_out out{};
    in.chunks_execute     = &chunk;
    in.num_chunks_execute = 1;

    {
        scoped_timing t(timing::get().submit);
        if (hlthunk_command_submission(fd_, &in, &out) != 0) {
            return 0;
        }
    }
    return out.seq;
}

uint64_t hlthunk_session::submit_at(uint64_t cb_va, uint32_t cb_size, uint32_t qid) {
    if (!ok() || cb_va == 0 || cb_size == 0) {
        fprintf(stderr, "ggml-gaudi: submit_at refused before the ioctl: ok=%d fd=%d cb=0x%llx "
                        "size=%u qid=%u\n",
                (int) ok(), fd_, (unsigned long long) cb_va, cb_size, qid);
        return 0;
    }
    if (const char * t = getenv("GGML_GAUDI_CS_TRACE"); t != nullptr && t[0] != '\0') {
        fprintf(stderr, "[cs-trace] submit_at cb=0x%llx size=%u qid=%u\n",
                (unsigned long long) cb_va, cb_size, qid);
    }
    last_was_sched_ = false;  // wait() must use hlthunk_wait_for_cs for this CS
    hl_cs_chunk chunk{};
    chunk.cb_handle      = cb_va;  // a device VA (SRAM/DRAM CB), not a kernel handle
    chunk.queue_index    = qid;
    chunk.cb_size        = cb_size;
    // the working reference (HCK test core, notes §23) sets USER_ALLOC_CB on
    // SRAM chunks too: the flag means "cb_handle is a user-supplied device VA",
    // not "host-mapped"
    chunk.cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;

    hlthunk_cs_in  in{};
    hlthunk_cs_out out{};
    in.chunks_execute     = &chunk;
    in.num_chunks_execute = 1;

    {
        scoped_timing t(timing::get().submit);
        if (hlthunk_command_submission(fd_, &in, &out) != 0) {
            fprintf(stderr, "ggml-gaudi: submit_at: ioctl failed (cb 0x%llx size %u qid %u): %s\n",
                    (unsigned long long) cb_va, cb_size, qid, strerror(errno));
            return 0;
        }
    }
    if (out.seq == 0) {
        fprintf(stderr, "ggml-gaudi: submit_at: ioctl ok but seq 0 (cb 0x%llx size %u qid %u)\n",
                (unsigned long long) cb_va, cb_size, qid);
    }
    return out.seq;
}

uint64_t hlthunk_session::submit_at_group(const cb_at * cbs, uint32_t n) {
    if (!ok() || cbs == nullptr || n == 0 || n > max_cs_chunks) {
        return 0;
    }
    // direct-CS only: the sched-ARC envelope and the scal ccb ring each
    // dispatch a single engine group, so a multi-qid group cannot ride them
    if (gaudi_submit_transport_from_env() != submit_transport::legacy) {
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (cbs[i].cb_va == 0 || cbs[i].cb_size == 0) {
            return 0;
        }
    }
    last_was_sched_ = false;  // wait() must use hlthunk_wait_for_cs for this CS

    if (const char * t = getenv("GGML_GAUDI_CS_TRACE"); t != nullptr && t[0] != '\0') {
        for (uint32_t i = 0; i < n; i++) {
            fprintf(stderr, "[cs-trace] submit_group[%u/%u] cb=0x%llx size=%u qid=%u\n", i, n,
                    (unsigned long long) cbs[i].cb_va, cbs[i].cb_size, cbs[i].qid);
        }
    }

    std::vector<hl_cs_chunk> chunks(n);
    for (uint32_t i = 0; i < n; i++) {
        chunks[i].cb_handle      = cbs[i].cb_va;  // device VA, like submit_at
        chunks[i].queue_index    = cbs[i].qid;
        chunks[i].cb_size        = cbs[i].cb_size;
        chunks[i].cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;
    }

    hlthunk_cs_in  in{};
    hlthunk_cs_out out{};
    in.chunks_execute     = chunks.data();
    in.num_chunks_execute = n;
    {
        scoped_timing t(timing::get().submit);
        if (hlthunk_command_submission(fd_, &in, &out) != 0) {
            fprintf(stderr, "ggml-gaudi: submit_at_group: ioctl failed for %u chunks: %s\n", n,
                    strerror(errno));
            return 0;
        }
    }
    return out.seq;
}

uint32_t hlthunk_session::completion_dcore(uint32_t qid) {
    if (const char * v = getenv("GAUDI_SM_DCORE"); v != nullptr && v[0] != '\0') {
        const unsigned long n = strtoul(v, nullptr, 0);
        if (n < 4) {
            return (uint32_t) n;
        }
    }
    const uint32_t dcore = gaudi2_qid_dcore(qid);
    return dcore < 4 ? dcore : 0;  // global QMAN: the historic dcore0
}

uint64_t hlthunk_session::submit(cb_buffer & cb, uint32_t payload_bytes, uint32_t qid) {
    if (!ok() || cb.device_va == 0 || payload_bytes == 0 || payload_bytes > cb.capacity) {
        return 0;
    }

    const submit_transport transport = gaudi_submit_transport_from_env();
    if (const char * t = getenv("GGML_GAUDI_CS_TRACE"); t != nullptr && t[0] != '\0') {
        fprintf(stderr, "[cs-trace] submit cb=0x%llx size=%u qid=%u transport=%d\n",
                (unsigned long long) cb.device_va, payload_bytes, qid, (int) transport);
    }
    if (transport != submit_transport::legacy) {
        // completion DB lazily brings up CQ + sync objects on first use (its
        // init CB rides the selected transport too — gaudi_dispatch_ecb routes
        // the debug envelope or the scal ccb ring). The ccb transport only
        // dispatches to TPC groups, so its init CB goes to the launch queue
        // (the copy queue is a PDMA group there).
        const uint32_t init_qid = transport == submit_transport::stream ? launch_qid_ : copy_qid();
        if (!comp_.ensure_init(fd_, hw_ip_, init_qid, completion_dcore(init_qid))) {
            return 0;
        }
        payload_bytes = comp_.patch_group_tail((uint8_t *) cb.host, cb.capacity, payload_bytes,
                                               /*first_in_group*/ true, /*group_chunks*/ 1);
        if (payload_bytes == 0 || !gaudi_dispatch_ecb(fd_, cb.device_va, payload_bytes, qid)) {
            return 0;
        }
        last_was_sched_ = true;
        return comp_.next_seq();
    }

    last_was_sched_ = false;
    return submit_legacy(cb, payload_bytes, qid);
}

uint64_t hlthunk_session::submit_group(cb_buffer * cbs, const uint32_t * payloads, uint32_t n, uint32_t qid) {
    if (!ok() || cbs == nullptr || payloads == nullptr || n == 0) {
        return 0;
    }
    const submit_transport transport = gaudi_submit_transport_from_env();
    if (transport == submit_transport::legacy) {
        // legacy transport: fall back to one CS with n chunks
        std::vector<hl_cs_chunk> chunks(n);
        for (uint32_t i = 0; i < n; i++) {
            chunks[i].cb_handle      = cbs[i].device_va;
            chunks[i].queue_index    = qid;
            chunks[i].cb_size        = payloads[i];
            chunks[i].cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;
        }
        hlthunk_cs_in  in{};
        hlthunk_cs_out out{};
        in.chunks_execute     = chunks.data();
        in.num_chunks_execute = n;
        last_was_sched_       = false;
        return hlthunk_command_submission(fd_, &in, &out) != 0 ? 0 : out.seq;
    }

    // see submit(): the ccb transport brings the completion DB up on the
    // launch queue, the envelope path keeps using the copy queue
    const uint32_t init_qid = transport == submit_transport::stream ? launch_qid_ : copy_qid();
    if (!comp_.ensure_init(fd_, hw_ip_, init_qid, completion_dcore(init_qid))) {
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t grown = comp_.patch_group_tail((uint8_t *) cbs[i].host, cbs[i].capacity, payloads[i],
                                                      /*first_in_group*/ i == 0, n);
        if (grown == 0 || !gaudi_dispatch_ecb(fd_, cbs[i].device_va, grown, qid)) {
            return 0;
        }
    }
    last_was_sched_ = true;
    return comp_.next_seq();
}

bool hlthunk_session::wait(uint64_t seq, uint64_t timeout_us, uint32_t * status) {
    if (!ok() || seq == 0) {
        return false;
    }

    if (last_was_sched_) {
        // no CS seq exists on the sched-ARC path — seq is the completion
        // counter handed out at submit time
        return comp_.wait(seq, timeout_us, status);
    }

    uint32_t st = 0;
    {
        scoped_timing t(timing::get().wait);
        if (hlthunk_wait_for_cs(fd_, seq, timeout_us, &st) != 0) {
            return false;
        }
    }
    if (status != nullptr) {
        *status = st;
    }
    return st == GAUDI_HL_WAIT_CS_STATUS_COMPLETED;
}

hlthunk_session::cb_buffer & hlthunk_session::copy_cb_for(size_t bytes) {
    if (!copy_cb_ready_ || copy_cb_.capacity < bytes) {
        free_cb(copy_cb_);
        copy_cb_ready_ = alloc_cb(copy_cb_, bytes);
        if (!copy_cb_ready_) {
            copy_cb_ = cb_buffer{};
        }
    }
    return copy_cb_;
}

bool hlthunk_session::lin_dma_copy(uint64_t src_va, uint64_t dst_va, uint32_t size) {
    if (!ok() || size == 0) {
        return false;
    }

    // One CS of <= stage_chunk_ LIN_DMA packets on the copy qid, submitted from
    // a persistent user CB. Splitting is not about speed (a 16 KiB..4 MiB packet
    // sweep is flat): a single very large LinDma has failed outright before, and
    // this path now also carries the multi-MiB bounce copies.
    // No fence and no barriers: on a device whose QMAN fence counters were never
    // initialised (no scal/FW init) the fence never retires, the CS aborts with
    // status 1, and every later device_memory_alloc fails. The bring-up copies
    // (§24) have always used this bare form; the copy path now matches.
    cb::builder b;
    for (uint32_t off = 0; off < size; off += (uint32_t) stage_chunk_) {
        const uint32_t n = (uint32_t) std::min<size_t>(stage_chunk_, size - off);
        b.lin_dma(src_va + off, dst_va + off, n, cb::barrier::none);
    }

    // one CB for every copy: a per-copy lifetime costs a ~194 us MMU teardown
    // on the free, and the tensor paths make tens of copies per decode pass
    cb_buffer & cb = copy_cb_for(b.bytes().size());
    if (cb.device_va == 0) {
        return false;
    }
    memcpy(cb.host, b.bytes().data(), b.bytes().size());

    const uint64_t seq = submit(cb, (uint32_t) b.bytes().size(), copy_qid_);
    uint32_t       cst = 0;
    const bool     okw = wait(seq, default_timeout_us(), &cst);
    if (!okw || cst != GAUDI_HL_WAIT_CS_STATUS_COMPLETED) {
        fprintf(stderr, "ggml-gaudi: LIN_DMA copy failed (seq %llu, status %u)%c",
                (unsigned long long) seq, cst, 10);
    }
    return seq != 0 && okw;
}

// Copies small enough to bounce through the copy staging buffer do: a
// host-mapped copy costs a `hlthunk_host_memory_map` (~35 us) plus a
// `hlthunk_memory_unmap` (~200 us on this driver -- a device-MMU teardown),
// and a decode step makes one set_tensor and one get_tensor, i.e. ~470 us per
// token in map/unmap alone. The staging buffer is mapped once for the
// session's lifetime, so the copy becomes memcpy -> d2d DMA (+ the reverse)
// and no ioctl. Larger copies (model weights at load) keep the map path.
static constexpr size_t copy_stage_max = 32u << 20;   // h552: 4 -> 32 MiB; the 12/20/24 MiB prefill copies leave the map path (pp512 -4.09 %)

// A/B kill switch for the bounce path (GGML_GAUDI_BOUNCE=0 restores the
// per-copy host map/unmap), so the effect can be attributed in one build.
static bool bounce_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_BOUNCE");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

bool hlthunk_session::copy_h2d(uint64_t dst_va, const void * src, size_t size) {
    if (!ok() || size == 0) {
        return false;
    }
    GGML_GAUDI_PROF_SPAN(prof_copy, "copy", "h2d", (long) size, 0, bounce_enabled() ? 1 : 0);
    // h746: GGML_GAUDI_SCAL_COPY routes the copy onto scal's own PDMA stream +
    // completion group. OFF (the default) returns nullptr here and the body
    // below runs byte-identically; the seam never reaches lin_dma_copy.
    if (scal_copy * sc = scal_copy_transport()) {
        return sc->h2d(dst_va, src, size);
    }
    if (bounce_enabled() && size <= copy_stage_max) {
        if (copy_stage_.host == nullptr && !copy_stage_failed_) {
            if (!staging_alloc(copy_stage_, copy_stage_max)) {
                copy_stage_failed_ = true;  // no bounce buffer: fall back below
            }
        }
        if (copy_stage_.host != nullptr) {
            memcpy(copy_stage_.host, src, size);
            return lin_dma_copy(copy_stage_.host_va, dst_va, (uint32_t) size);
        }
    }
    const uint64_t src_va = hlthunk_host_memory_map(fd_, const_cast<void *>(src), 0, size);
    if (src_va == 0) {
        return false;
    }
    const bool ok = lin_dma_copy(src_va, dst_va, (uint32_t) size);
    hlthunk_memory_unmap(fd_, src_va);
    return ok;
}

bool hlthunk_session::copy_d2h(void * dst, uint64_t src_va, size_t size) {
    if (!ok() || size == 0) {
        return false;
    }
    GGML_GAUDI_PROF_SPAN(prof_copy, "copy", "d2h", (long) size, 1, bounce_enabled() ? 1 : 0);
    // h746: see copy_h2d — OFF returns nullptr and the body below is unchanged.
    if (scal_copy * sc = scal_copy_transport()) {
        return sc->d2h(dst, src_va, size);
    }
    if (bounce_enabled() && size <= copy_stage_max) {
        if (copy_stage_.host == nullptr && !copy_stage_failed_) {
            if (!staging_alloc(copy_stage_, copy_stage_max)) {
                copy_stage_failed_ = true;
            }
        }
        if (copy_stage_.host != nullptr) {
            if (!lin_dma_copy(src_va, copy_stage_.host_va, (uint32_t) size)) {
                return false;
            }
            memcpy(dst, copy_stage_.host, size);
            return true;
        }
    }
    const uint64_t dst_map = hlthunk_host_memory_map(fd_, dst, 0, size);
    if (dst_map == 0) {
        return false;
    }
    const bool ok = lin_dma_copy(src_va, dst_map, (uint32_t) size);
    hlthunk_memory_unmap(fd_, dst_map);
    return ok;
}

// one LIN_DMA on the copy qid, submitted as a host-mapped user CB and waited
// with the raw CS (no completion DB, no transport selection)
static bool lin_dma_once(int fd, hlthunk_session & s, uint64_t src_va, uint64_t dst_va, uint32_t size) {
    cb::builder b;
    b.lin_dma(src_va, dst_va, size, cb::barrier::none);
    b.align_to(64);

    // the persistent copy CB: a per-call lifetime costs a ~200 us unmap on the
    // free, and these run once per chunk of every set_tensor/get_tensor
    hlthunk_session::cb_buffer & scratch = s.copy_cb_for(b.bytes().size());
    if (scratch.device_va == 0) {
        return false;
    }
    memcpy(scratch.host, b.bytes().data(), b.bytes().size());

    hl_cs_chunk chunk{};
    chunk.cb_handle      = scratch.device_va;
    chunk.queue_index    = s.copy_qid();
    chunk.cb_size        = (uint32_t) b.bytes().size();
    chunk.cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;
    hlthunk_cs_in  in{};
    hlthunk_cs_out out{};
    in.chunks_execute     = &chunk;
    in.num_chunks_execute = 1;
    bool ok;
    {
        scoped_timing t(timing::get().submit);
        ok = hlthunk_command_submission(fd, &in, &out) == 0 && out.seq != 0;
    }
    if (ok) {
        uint32_t st = 0;
        scoped_timing t(timing::get().wait);
        ok = hlthunk_wait_for_cs(fd, out.seq, hlthunk_session::default_timeout_us(), &st) == 0 &&
             st == GAUDI_HL_WAIT_CS_STATUS_COMPLETED;
    }
    return ok;   // the CB stays mapped for the next copy
}

// large userptr mappings are not reliable in one shot (the 24-partition
// launch staging is 192 KB and failed outright — "CB staging failed" — then
// took the device down). Split above 64 KB only: this one-shot form pays a CS
// submit+wait per chunk, so it stays coarse. staging_upload() splits the same
// way but packs every packet into ONE CB, so it pays a single round trip.
constexpr size_t kCopyChunk = 64 * 1024;

bool hlthunk_session::staging_alloc(staging_buffer & s, size_t bytes) {
    if (!ok() || bytes == 0 || s.host != nullptr) {
        return false;
    }
    s.host = cb_alloc_host(bytes);
    if (s.host == nullptr) {
        return false;
    }
    memset(s.host, 0, bytes);
    {
        scoped_timing t(timing::get().host_map);
        s.host_va = hlthunk_host_memory_map(fd_, s.host, /*hint*/ 0, bytes);
    }
    if (s.host_va == 0) {
        cb_free_host(s.host);
        s.host = nullptr;
        return false;
    }
    s.capacity = bytes;

    // worst case program: one 24 B LinDma packet per staging_chunk
    const size_t packets = (bytes + stage_chunk_ - 1) / stage_chunk_;
    if (!alloc_cb(s.cb, packets * 32 + 256)) {
        staging_free(s);
        return false;
    }
    return true;
}

void hlthunk_session::staging_free(staging_buffer & s) {
    if (s.cb.host != nullptr) {
        free_cb(s.cb);
    }
    if (s.host_va != 0 && ok()) {
        scoped_timing t(timing::get().unmap_stage);
        hlthunk_memory_unmap(fd_, s.host_va);
    }
    if (s.host != nullptr) {
        cb_free_host(s.host);
    }
    s = staging_buffer{};
}

bool hlthunk_session::staging_upload(staging_buffer & s, uint64_t dst_va, size_t size) {
    return staging_upload_at(s, 0, dst_va, size);
}

bool hlthunk_session::staging_upload_at(staging_buffer & s, size_t src_off, uint64_t dst_va,
                                        size_t size) {
    if (!ok() || s.host == nullptr || s.host_va == 0 || dst_va == 0 || size == 0 ||
        src_off + size > s.capacity) {
        // Name the failing precondition: a bare "staging failed" at the launch
        // site sent the 2026-10-30 hunt down three wrong paths.
        fprintf(stderr, "ggml-gaudi: staging_upload refused: ok=%d host=%p host_va=0x%llx dst=0x%llx "
                       "src_off=%zu size=%zu capacity=%zu\n",
                       (int) ok(), s.host, (unsigned long long) s.host_va,
                       (unsigned long long) dst_va, src_off, size, s.capacity);
        return false;
    }

    cb::builder b;
    for (size_t off = 0; off < size; off += stage_chunk_) {
        const size_t n = std::min(stage_chunk_, size - off);
        b.lin_dma(s.host_va + src_off + off, dst_va + off, (uint32_t) n, cb::barrier::none);
    }
    b.align_to(64);
    const uint32_t cb_size = (uint32_t) b.bytes().size();
    if (cb_size > s.cb.capacity) {
        fprintf(stderr, "ggml-gaudi: staging_upload CB too small: %u > %zu\n", cb_size, s.cb.capacity);
        return false;
    }
    memcpy(s.cb.host, b.bytes().data(), cb_size);

    const uint64_t seq = submit_at(s.cb.device_va, cb_size, copy_qid());
    if (seq == 0) {
        fprintf(stderr, "ggml-gaudi: staging_upload submit rejected (%zu B, cb %u B, cb_va=0x%llx)\n",
                size, cb_size, (unsigned long long) s.cb.device_va);
        return false;
    }
    if (!wait(seq, default_timeout_us())) {
        fprintf(stderr, "ggml-gaudi: staging_upload wait failed (seq %llu, %zu B, cb %u B)\n",
                       (unsigned long long) seq, size, cb_size);
        return false;
    }
    return true;
}

bool hlthunk_session::copy_h2d_direct(uint64_t dst_va, const void * src, size_t size) {
    if (!ok() || size == 0) {
        return false;
    }
    // Map the whole range ONCE and split only the DMA: a single large LIN_DMA
    // does not retire (h4-notes §9), but the mapping has no such limit -- the
    // persistent staging image maps 192 KiB the same way. Mapping per 64 KiB
    // chunk instead cost a ~190 us unmap per chunk, and a decode pass makes ~78
    // of them (§25.6). If a large map is refused, fall back to per-chunk.
    uint64_t sva = 0;
    {
        scoped_timing t(timing::get().host_map);
        sva = hlthunk_host_memory_map(fd_, const_cast<void *>(src), 0, size);
    }
    if (sva == 0) {
        return copy_h2d_direct_chunked(dst_va, src, size);
    }
    bool ok = true;
    for (size_t off = 0; off < size && ok; off += kCopyChunk) {
        const size_t n = std::min(kCopyChunk, size - off);
        ok             = lin_dma_once(fd_, *this, sva + off, dst_va + off, (uint32_t) n);
        if (!ok) {
            fprintf(stderr, "ggml-gaudi: copy_h2d_direct: LIN_DMA failed (%zu B at +%zu -> 0x%llx)\n", n,
                    off, (unsigned long long) (dst_va + off));
        }
    }
    {
        scoped_timing t(timing::get().unmap_copy);
        hlthunk_memory_unmap(fd_, sva);
    }
    return ok;
}

// Fallback for a host range the driver refuses to map in one shot: the old
// per-chunk map/DMA/unmap (one ~190 us unmap per chunk -- avoid in steady state).
bool hlthunk_session::copy_h2d_direct_chunked(uint64_t dst_va, const void * src, size_t size) {
    bool ok = true;
    for (size_t off = 0; off < size && ok; off += kCopyChunk) {
        const size_t n     = std::min(kCopyChunk, size - off);
        uint64_t     chunk = 0;
        {
            scoped_timing t(timing::get().host_map);
            chunk = hlthunk_host_memory_map(fd_, const_cast<char *>((const char *) src + off), 0, n);
        }
        if (chunk == 0) {
            fprintf(stderr, "ggml-gaudi: copy_h2d_direct: host map failed (%zu B at +%zu, ptr %p)\n", n,
                    off, src);
            return false;
        }
        ok = lin_dma_once(fd_, *this, chunk, dst_va + off, (uint32_t) n);
        if (!ok) {
            fprintf(stderr, "ggml-gaudi: copy_h2d_direct: LIN_DMA failed (%zu B at +%zu -> 0x%llx)\n", n,
                    off, (unsigned long long) (dst_va + off));
        }
        {
            scoped_timing t(timing::get().unmap_copy);
            hlthunk_memory_unmap(fd_, chunk);
        }
    }
    return ok;
}

bool hlthunk_session::copy_d2h_direct(void * dst, uint64_t src_va, size_t size) {
    if (!ok() || size == 0) {
        return false;
    }
    const uint64_t dst_map = hlthunk_host_memory_map(fd_, dst, 0, size);
    if (dst_map == 0) {
        return false;
    }
    const bool ok = lin_dma_once(fd_, *this, src_va, dst_map, (uint32_t) size);
    { scoped_timing t(timing::get().unmap_d2h); hlthunk_memory_unmap(fd_, dst_map); }
    return ok;
}

// per-fd session cache: one process-wide lookup, never closes the fds (the
// device impl owns them); a null entry keeps a default (ok()==false) session.
// (Tracked as the D10/D11 "state keyed by fd" debt: moving it behind the
// device object is a registry-API change, not a teardown fix.)
namespace {

std::map<int, std::unique_ptr<hlthunk_session>> & session_cache() {
    static std::map<int, std::unique_ptr<hlthunk_session>> sessions;
    return sessions;
}

std::mutex & session_cache_mutex() {
    static std::mutex mu;
    return mu;
}

}  // namespace

hlthunk_session & gaudi_session_for_fd(int fd) {
    std::lock_guard<std::mutex> lock(session_cache_mutex());
    auto &                      entry = session_cache()[fd];
    if (entry == nullptr) {
        entry = std::make_unique<hlthunk_session>();
        entry->attach(fd);
    }
    return *entry;
}

// h612: non-creating lookup for teardown paths (scal_stream::release/find must
// not attach a session just to drop one).
hlthunk_session * gaudi_session_peek(int fd) {
    std::lock_guard<std::mutex> lock(session_cache_mutex());
    auto it = session_cache().find(fd);
    return it == session_cache().end() ? nullptr : it->second.get();
}

// h612: the per-fd scal ring, owned by this long-standing object. Created on
// first use and destroyed by ~hlthunk_session (member order: ring before the
// debug holder it releases into).
scal_stream * hlthunk_session::stream(bool create, std::string * err) {
    if (!create) {
        return stream_.get();
    }
    if (stream_) {
        return stream_.get();
    }
    if (!ok()) {
        if (err != nullptr) {
            *err = "scal stream: session has no device fd";
        }
        return nullptr;
    }
    std::unique_ptr<scal_stream> owned = scal_stream::create(fd_, &debug_, err);
    if (!owned) {
        return nullptr;
    }
    stream_ = std::move(owned);
    return stream_.get();
}

void hlthunk_session::release_stream() {
    stream_.reset();
}

// h746: the GGML_GAUDI_SCAL_COPY transport. Lazily resolved from the session's
// existing scal handle (the operands shim's scal_init); nullptr when the seam is
// off, scal_init has not run, or the streams cannot be resolved — in every one
// of those cases copy_h2d/copy_d2h keep today's exact body.
scal_copy * hlthunk_session::scal_copy_transport() {
    if (!scal_copy::enabled() || !ok()) {
        return nullptr;
    }
    if (scal_copy_) {
        return scal_copy_.get();
    }
    scal_operands * ops = scal();  // borrowed; set by the device when the operands seam is on
    void *          sh  = ops != nullptr ? ops->scal_handle() : nullptr;
    if (sh == nullptr) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "ggml-gaudi: GGML_GAUDI_SCAL_COPY=1 but scal_init has not run "
                            "(set GGML_GAUDI_SCAL_OPERANDS=1); copies keep the legacy CS\n");
        }
        return nullptr;
    }
    std::string err;
    scal_copy_ = scal_copy::open(sh, &err);
    if (!scal_copy_) {
        fprintf(stderr, "ggml-gaudi: GGML_GAUDI_SCAL_COPY: transport open failed: %s\n", err.c_str());
        return nullptr;
    }
    return scal_copy_.get();
}

bool gaudi_session_copy_h2d(int fd, uint64_t dst_va, const void * src, size_t size) {
    return gaudi_session_for_fd(fd).copy_h2d(dst_va, src, size);
}

bool gaudi_session_copy_d2h(int fd, void * dst, uint64_t src_va, size_t size) {
    return gaudi_session_for_fd(fd).copy_d2h(dst, src_va, size);
}

} // namespace ggml::gaudi
