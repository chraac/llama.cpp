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

// ggml-gaudi — Intel Gaudi (Habana HPU) backend.
//
// H1 state: devices are probed through the hlthunk shim (the real library on
// a device host, or the CI stub via GGML_GAUDI_FAKE — under the stub a device
// VA is a host pointer, which makes the whole path hardware-free); buffers
// allocate via hlthunk device memory; ADD (f32) is claimed and runs through
// the mock launcher (GGML_GAUDI_STUB_COMPUTE=1 CPU-computes it). The hlthunk
// loader (CB packets, TPC kernels) and the real DMA copy path are H3.
// Nothing here links vendor code — libhlthunk is dlopen'd at runtime.

#include "ggml-gaudi.h"

#include "gaudi-backend-knobs.h"
#include "gaudi-cont-claim.h"
#include "gaudi-f16-copy.h"
#include "gaudi-fp8.h"
#include "gaudi-h1441-claims.h"  // h1441: HC post / scalar MUL / attention CONT form predicates
#include "gaudi-h1443-claims.h"  // h1443: MoE dim0-broadcast MUL and narrow decode-only CONCAT form predicates
#include "gaudi-conv-update-claims.h"  // h1479 L3: the decode conv-update claim forms
#include "gaudi-sigmoid-exact-gate.h"  // h1440: the exact-SIGMOID claim's decode-form gate
#include "gaudi-scale-decode-gate.h"  // h1443: the exact-SCALE decode claim's shape gate
#include "gaudi-router-claim.h"  // h1451: the MoE router chain's decode form predicates
#include "gaudi-router-chain.h"  // h1451 Stage B: the fused router chain plan
#include "gaudi-host-cpu-timer.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-host-map.h"
#include "gaudi-moe-id.h"
#include "gaudi-ops.h"
#include "gaudi-ops-knobs.h"
#include "gaudi-pass-fold.h"
#include "gaudi-prof.h"
#include "gaudi-scal-operands.h"
#include "gaudi-shared-launcher.h"
#include "gaudi-timing.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <dlfcn.h>
#include <execinfo.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define GGML_GAUDI_NAME "GAUDI"

// compose forwards unset knobs as EMPTY STRINGS, so a presence check is not an
// "is enabled" check. The values themselves are read once, in backend_knobs.

// h1327: a plain member read, not a per-copy environment lookup.
static bool q8_trace_on() {
    return ggml::gaudi::backend_knobs::instance().q8_trace();
}

// h1293: Route A -- the decode-only conv-cluster claim. OFF unless set to a
// value other than ""/"0" (compose forwards an unset knob as empty).
static bool concat_decode_on() {
    return ggml::gaudi::backend_knobs::instance().concat_decode();
}

// h1191: default-ON bisect knob for the host-KV L10 fault. FILL=0 stops the
// build recording GGML_OP_FILL into the prepared-pass entry AND restores the
// h1187 bypass (a fill-bearing graph is not cached at all). Inert when unset.
static bool pass_cache_fill_on() {
    return ggml::gaudi::backend_knobs::instance().pass_cache_fill();
}

// h1240: can the softplus x scale fusion take THIS softplus node? The fusion
// (gaudi-ops.cpp: bias_sp_pairs / bias_mul_pairs, armed by gemv_sp_on() and
// gated by gemv_bias_shape) exists for exactly one chain in a single-column
// (decode) graph:
//
//     MUL_MAT(W q4_0 {k = 5120, n = 48}, x {5120, 1}) -> ADD(bias {48}) -> SOFTPLUS -> MUL(scale)
//
// with the ADD's GEMM side reaching it through a pure RESHAPE (qwen35.cpp:
// alpha = build_lora_mm(...); alpha = ggml_reshape_3d(...); alpha_biased =
// ggml_add(alpha, ssm_dt); alpha_softplus = ggml_softplus(alpha_biased)).
// The first scoped attempt (dev 6c2125a559) demanded a DIRECT MUL_MAT and so
// never matched the node it was written for: the census was identical on both
// arms and the claim did nothing. sp_gemm_base() follows the view chain.
//
// The pairing is decided at LAUNCH time, and a claimed node that does not pair
// there runs as the STANDALONE ggml_unary_softplus body, which is inexact for
// this model's gate values. The first attempt at this default (dev 739169707)
// claimed every graph, so every n_tok > 1 graph ran that standalone body and
// the 27B's greedy text changed from the first generated token. So the claim
// is restricted to the producer side of the chain the fusion is gated for;
// anything else stays on the CPU exactly as before.
static const struct ggml_tensor * sp_gemm_base(const struct ggml_tensor * t) {
    for (int depth = 0; t != nullptr && depth < 8; depth++) {
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_CONT) {
            t = t->src[0];
            continue;
        }
        return t;
    }
    return nullptr;
}

static bool sp_fusable(const struct ggml_tensor * sp) {
    if (sp == nullptr || sp->op != GGML_OP_UNARY || sp->type != GGML_TYPE_F32) {
        return false;
    }
    const struct ggml_tensor * add = sp->src[0];
    if (add == nullptr || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32) {
        return false;
    }
    const struct ggml_tensor * gemv  = nullptr;
    const struct ggml_tensor * bias  = nullptr;
    for (int i = 0; i < 2; i++) {
        const struct ggml_tensor * s = add->src[i];
        if (s == nullptr) {
            continue;
        }
        const struct ggml_tensor * b = sp_gemm_base(s);
        if (b != nullptr && b->op == GGML_OP_MUL_MAT && b->type == GGML_TYPE_F32) {
            gemv = b;
        } else {
            bias = s;
        }
    }
    if (gemv == nullptr || bias == nullptr || bias->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(bias) || ggml_nelements(bias) != 48) {
        return false;
    }
    const struct ggml_tensor * w = gemv->src[0];
    const struct ggml_tensor * x = gemv->src[1];
    if (w == nullptr || x == nullptr) {
        return false;
    }
    // gemv_bias_shape's natural-plane arm: q4, n == 48, k == 5120, n_tok == 1
    return w->type == GGML_TYPE_Q4_0 && gemv->ne[0] == 48 && w->ne[0] == 5120 && x->ne[1] == 1;
}

// h192: STRICT opt-in knob for the strided RMS_NORM claim. Unlike an on-form
// knob, the literal "0" is the OFF arm: compose always sets a listed knob, and
// the pre-card A/B needs a host-set value that rejects the claim (h194 reads
// it). OFF when unset, empty, or exactly "0"; ON otherwise. Default OFF.
static bool rms_strided_enabled() {
    return ggml::gaudi::backend_knobs::instance().rms_strided();
}

// h1201: the two knobs behind the scalar l2-norm SCALE fold claim. Read from
// the backend knob table (the supports_op analogue of gaudi-ops.cpp's
// rms_norm_scale_on / rms_norm_scale_s_on) so this TU never references the
// gaudi-ops.cpp anonymous-namespace predicates directly. The semantics MUST
// match those definitions byte for byte:
//   hold (GGML_GAUDI_RMS_NORM_SCALE)    : default ON  (unset/empty/"0"[no] ... on)
//   fold (GGML_GAUDI_RMS_NORM_SCALE_S)  : default ON  (unset/empty/"0"[no] ... on; "0" is the same-binary OFF A/B arm)
static bool rms_norm_scale_hold_on() {
    return ggml::gaudi::backend_knobs::instance().rms_norm_scale();
}
static bool rms_norm_scale_fold_on() {
    return ggml::gaudi::backend_knobs::instance().rms_norm_scale_s();
}

// h747: opt-in device-resident BF16 weights (design (a) from h739). STRICT
// opt-in, the rms_strided_enabled form: OFF when unset, empty, or exactly "0";
// ON otherwise. With it on, supports_op admits a BF16 MUL_MAT weight in the
// model loader's *placement probe* (llama-model-loader.cpp:1071-1072, sets only
// w->buffer with a size-0 dummy and leaves w->data null) so select_weight_buft
// (:1080) picks the Gaudi DEVICE buffer instead of the host/CPU one. The load's
// set_tensor (ggml-gaudi.cpp:343) then h2d-copies each weight once, and the
// loader's non-mmap staging path (llama-model-loader.cpp:1683-1695/1824-1835)
// reads one tensor at a time and frees the staging buffer on return -- the host
// never holds the 50.9 GiB. Runtime claims are unchanged: a real node carries a
// placed weight (w->data != nullptr), so batched (prefill >1-token) BF16 stays
// a CPU node exactly as shipped; only the 512-token placement probe is admitted.
// BF16-only in effect: F16/F32/quant weights take their existing branches.
static bool weight_on_device_enabled() {
    return ggml::gaudi::backend_knobs::instance().weight_on_device();
}

// h783/h1357: the supports_op copy of the claim's seam selector (NOT shared
// across TUs). GGML_GAUDI_MME_DT is three-state: absent/empty is AUTO (follow
// the weight: BF16 -> bf16 seam, F16 -> fp16 seam); the literal "bf16" pins
// the bf16 seam; any other non-empty value pins the fp16 seam. This returns the
// same enum the claim's ops_knobs does, and mme_seam_is_bf16() is the same
// rule, so the supports_op terms stay a subset of the claim.
static ggml::gaudi::mme_dt_t mme_dt_selector() {
    return ggml::gaudi::backend_knobs::instance().mme_dt();
}

// h758: the DEVICE buffer type's per-allocation ceiling. ggml's
// ggml_backend_buft_alloc_buffer_n_plan (ggml-backend.cpp:57-89) flushes a
// planned buffer whenever the next tensor would push it past get_max_size, so a
// finite value here splits the 27B's 51,246,632,960-B weight context into N
// TENSOR-ALIGNED real gaudi buffers wrapped in a multi_buffer
// (ggml-backend.cpp:150-157): no hand-rolled chunk list, no get_base change, no
// init_tensor rewrite, and every tensor->buffer stays a real device buffer. A
// request at or below the ceiling plans exactly one buffer, so the OFF path is
// unchanged. The KMD rounds each hlthunk_device_memory_alloc up to a 768 MiB
// page, so the default is picked for zero page waste at that size: 12 GiB = 16
// pages, 4 chunks x 16 = 64 pages = 48 GiB exactly, whereas 16 GiB = 22/22/21
// pages = 65 pages (one page wasted). The value is a projection from h760's
// arithmetic until the card accepts it (h759). Read once in backend_knobs.
static size_t device_max_alloc_bytes() {
    return ggml::gaudi::backend_knobs::instance().device_max_alloc_bytes();
}

// Debug: `GGML_GAUDI_CLAIM_OFF=GLU,MUL_MAT,...` (comma list of ggml op names)
// makes supports_op reject those ops, so one card run per op can bisect a
// composed-graph numerics problem down to the claim that causes it. The
// environment read is in backend_knobs; the per-node list scan stays here.
static bool claim_off(const char * op_name) {
    const char * v = ggml::gaudi::backend_knobs::instance().claim_off();
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    const size_t n = strlen(op_name);
    for (const char * p = v; *p != '\0';) {
        const char * e   = strchr(p, ',');
        const size_t len = e != nullptr ? (size_t) (e - p) : strlen(p);
        if (len == n && strncmp(p, op_name, n) == 0) {
            return true;
        }
        if (e == nullptr) {
            break;
        }
        p = e + 1;
    }
    return false;
}

// Buffer alignment (design-notes §3): device allocations guarantee 128 bytes,
// 256 leaves headroom for later hlthunk/DMA tile alignment without an
// ABI-visible change.
#define GGML_GAUDI_BUFFER_ALIGNMENT 256

/**
 * @brief Static information about the Gaudi devices on this host.
 *
 * The probe runs in the constructor; the function-local static in
 * ggml_gaudi_info() gives thread-safe single construction (C++ magic
 * statics). Devices exist only through the hlthunk shim (design-notes §6):
 * the real library on a device host, or the CI stub via GGML_GAUDI_FAKE —
 * under the stub a device VA is a host pointer, which is what makes the H1
 * host-side paths testable without hardware. When no library can be loaded,
 * the /dev/accel/accelN devfs count is logged as a diagnostic (KMD present
 * but userspace missing) and 0 devices are reported.
 */
struct ggml_gaudi_device_info {
    const int32_t device_count;

    ggml_gaudi_device_info() : device_count(probe_device_count()) {}

    /**
     * @brief Probes the host for Gaudi devices.
     *
     * Devices exist only through the hlthunk shim (design-notes §6): the real
     * library on a device host, or the CI stub via GGML_GAUDI_FAKE — under the
     * stub a device VA is a host pointer, which is what makes the H1 host-side
     * paths testable without hardware. When no library can be loaded, the
     * /dev/accel/accelN devfs count is logged as a diagnostic (KMD present but
     * userspace missing) and 0 devices are reported.
     */
    static int32_t probe_device_count() {
        if (!gaudi_hlthunk_load()) {
            int32_t present = 0;

            std::error_code ec;
            for (const auto & entry : std::filesystem::directory_iterator("/dev/accel", ec)) {
                std::string name = entry.path().filename().string();

                // keep accelN only (skip accelControlDcp* etc.)
                if (name.size() <= 5 || name.compare(0, 5, "accel") != 0 ||
                    !std::all_of(name.begin() + 5, name.end(),
                                 [](char c) { return std::isdigit((unsigned char) c); })) {
                    continue;
                }

                if (present < GGML_GAUDI_MAX_DEVICES) {
                    present++;
                }
            }

            if (present > 0) {
                GGML_LOG_WARN(
                    "ggml_gaudi_device_info: %d Gaudi device(s) present under /dev/accel but no hlthunk library "
                    "loaded — reporting 0 devices\n",
                    present);
            }

            return 0;
        }

        // negative returns are -errno (e.g. no device/driver) — treat as none
        int32_t count = hlthunk_get_device_count(HLTHUNK_DEVICE_DONT_CARE);
        if (count > 0) {
            count = std::min(count, GGML_GAUDI_MAX_DEVICES);
        } else {
            count = 0;
        }

        GGML_LOG_INFO("ggml_gaudi_device_info: %d Gaudi device(s) via %s%s\n", count, gaudi_hlthunk_loaded_path(),
                      gaudi_hlthunk_is_stub() ? " (stub)" : "");

        return count;
    }
};

static const ggml_gaudi_device_info & ggml_gaudi_info() {
    static ggml_gaudi_device_info info;
    return info;
}

// gaudi buffer
//
// Accessors and the interface vtable are members of this class, same idiom as
// the backend/device/registry below — the ggml_backend_buffer itself is
// allocated by ggml_backend_buffer_init with context = this object. Device
// buffers hold a hlthunk allocation (fd + handle + mapped device VA — one
// alloc per ggml_backend_buffer, design-notes §3); host-staging buffers are
// plain host malloc, and pinning them into the device MMU
// (hlthunk_host_memory_map) starts mattering when the device actually reads
// them (H3+). Under the CI stub a device VA is a host pointer, so both paths
// run everywhere.

// defined after the device impl; buffer allocation needs the device's fd
static int ggml_gaudi_device_fd(int32_t device);
// D17: the device object's repack arena (defined after the device impl; the
// buffer impl and the backend context borrow it).
static ggml::gaudi::gaudi_arena * ggml_gaudi_device_repack(int32_t device);
// h700: the device's scal operand shim (null unless GGML_GAUDI_SCAL_OPERANDS
// brought scal up); defined after the device impl like the fd/arena accessors.
static ggml::gaudi::scal_operands * ggml_gaudi_device_scal(int32_t device);
// h1363: free/total device memory for the load hook's f16-copy check; same
// numbers as ggml_backend_dev get_memory (scal pool when available, else the
// device's usable DRAM), defined after the device object.
static void ggml_gaudi_device_memory(int fd, size_t * free_bytes, size_t * total_bytes);
// D6 invalidation hub: one per device impl (defined after the device object),
// borrowed by Gaudi buffers and attached to by backend contexts. A host buffer
// has no owning device, so it notifies every device's hub.
static ggml::gaudi::gaudi_dispatch_hub * ggml_gaudi_device_hub(int32_t device);
static std::vector<ggml::gaudi::gaudi_dispatch_hub *> ggml_gaudi_device_hubs_all();
// h1364b: the device's active backend launcher, keyed by its device fd, for
// the load hook's TPC dequant launch (set_tensor has no backend context
// pointer). Registered by the context constructor and removed by free().
static ggml::gaudi::launcher * ggml_gaudi_load_launcher(int fd);
static void ggml_gaudi_register_load_launcher(int fd, ggml::gaudi::launcher * l);
static void ggml_gaudi_unregister_load_launcher(int fd, ggml::gaudi::launcher * l);

// Design S: one shared launcher per device (see gaudi-shared-launcher.h). The
// context, the buffer vtables and the load hook all borrow the device's single
// launcher and serialize through its slot mutex. Defined after the device
// objects and the load-launcher map; forward-declared here because the context
// (and the device destructor) appear earlier in the file.
struct ggml_backend_gaudi_device_impl;
static ggml_backend_gaudi_device_impl * gaudi_device_for_fd(int fd);
static ggml_backend_gaudi_device_impl * gaudi_device_impl_for_device(int32_t device);
static std::recursive_mutex &           gaudi_device_launch_mu_for_device(int32_t device);
static ggml::gaudi::shared_launcher_slot * gaudi_device_launch_slot_for_fd(int fd);
static bool                             gaudi_shared_launcher_enabled();
static std::shared_ptr<ggml::gaudi::launcher> gaudi_shared_launcher_for_device(
    ggml_backend_gaudi_device_impl * impl);
static std::shared_ptr<ggml::gaudi::launcher> gaudi_context_make_owned_launcher(int32_t device);
static ggml::gaudi::launcher * gaudi_context_bind_launcher(
    int32_t device, const std::shared_ptr<ggml::gaudi::launcher> & owned);
static void gaudi_shared_context_add_ref(int32_t device);
static void gaudi_shared_context_release_ref(ggml_backend_gaudi_device_impl * impl, int fd,
                                             ggml::gaudi::launcher * l);
static void gaudi_drain_for_range_locked(int fd, uint64_t addr, uint64_t bytes);
static void gaudi_device_release_shared_launcher(ggml_backend_gaudi_device_impl * impl);

// Run `fn` under the launch-slot mutex of the device that owns `fd` (a host
// buffer, fd < 0, has no device slot: run unguarded). Recursive: a buffer
// callback may already be inside a graph compute on this thread.
template <typename Fn>
static void with_gaudi_launch_lock_for_fd(int fd, Fn && fn) {
    ggml::gaudi::shared_launcher_slot * slot = gaudi_device_launch_slot_for_fd(fd);
    if (slot != nullptr) {
        std::lock_guard<std::recursive_mutex> lock(slot->mu);
        fn();
    } else {
        fn();
    }
}

struct ggml_backend_gaudi_buffer_impl {
    const int      fd;
    const uint64_t handle;  // hlthunk allocation handle (device buffers)
    const uint64_t base;    // device VA (device buffers) or host pointer (host buffers)
    const bool     host;
    // D17: the owning device's repack arena (nullptr for host buffers, whose
    // tensors are never repacked), and the per-tensor extras this buffer
    // created in init_tensor and owns until free_buffer.
    ggml::gaudi::gaudi_arena * arena;
    std::vector<std::unique_ptr<ggml::gaudi::gaudi_tensor_extra>> extras;
    // h700: when the buffer came from scal's global_hbm pool, `scal_buff` is the
    // opaque scal buffer handle and `base` is its device VA (handle is 0);
    // `scal_ops` is the borrowed shim that frees it. Both default to null, so a
    // shipped (seam-off) buffer takes the hlthunk handle path below verbatim.
    ggml::gaudi::scal_operands * const scal_ops;
    void * const                       scal_buff;
    // D6 invalidation hubs this buffer reports set_tensor/memset_tensor/clear/
    // free_buffer writes to: the owning device's hub for device buffers, every
    // device's hub for the stateless host buffer type.
    std::vector<ggml::gaudi::gaudi_dispatch_hub *> hubs;

    ggml_backend_gaudi_buffer_impl(int fd, uint64_t handle, uint64_t base, bool host,
                                   ggml::gaudi::gaudi_arena * arena = nullptr,
                                   ggml::gaudi::scal_operands * scal_ops = nullptr,
                                   void *                       scal_buff = nullptr,
                                   std::vector<ggml::gaudi::gaudi_dispatch_hub *> hubs = {}) :
        fd(fd),
        handle(handle),
        base(base),
        host(host),
        arena(arena),
        scal_ops(scal_ops),
        scal_buff(scal_buff),
        hubs(std::move(hubs)) {}

    void notify_tensor_write(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, size_t offset,
                             size_t size) {
        if (hubs.empty() || tensor == nullptr || tensor->data == nullptr || size == 0) {
            return;
        }
        ggml::gaudi::quant_write_event ev;
        ev.tensor = tensor;
        ev.buffer = buffer;
        const uint64_t begin = (uint64_t) (uintptr_t) ((const char *) tensor->data + offset);
        ev.raw = ggml::gaudi::quant_byte_range{ begin, begin + (uint64_t) size };
        if (!host) {
            ev.dev = ev.raw;
        }
        for (auto * h : hubs) {
            if (h != nullptr) {
                h->notify_write(ev);
            }
        }
    }

    void notify_buffer_clear(ggml_backend_buffer_t buffer) {
        if (hubs.empty()) {
            return;
        }
        const uint64_t raw_begin = base;
        const uint64_t raw_end   = base + buffer->size;
        const uint64_t dev_begin = host ? 0 : raw_begin;
        const uint64_t dev_end   = host ? 0 : raw_end;
        for (auto * h : hubs) {
            if (h != nullptr) {
                h->notify_clear((const struct ggml_backend_buffer *) buffer, raw_begin, raw_end, dev_begin,
                                dev_end);
            }
        }
    }

    void notify_buffer_free(ggml_backend_buffer_t buffer) {
        if (hubs.empty()) {
            return;
        }
        const uint64_t raw_begin = base;
        const uint64_t raw_end   = base + buffer->size;
        const uint64_t dev_begin = host ? 0 : raw_begin;
        const uint64_t dev_end   = host ? 0 : raw_end;
        for (auto * h : hubs) {
            if (h != nullptr) {
                h->notify_free((const struct ggml_backend_buffer *) buffer, raw_begin, raw_end, dev_begin,
                               dev_end);
            }
        }
    }

    ~ggml_backend_gaudi_buffer_impl() {
        if (host) {
            // P1a: this buffer may have been pinned into the device MMU on
            // first use (ggml-gaudi's host map registry). Drop the mapping
            // before the memory goes away. Foreign host buffers (the CPU buft
            // holding a -nkvo 1 KV cache) are not ours to unmap; their
            // mappings live until the fd closes.
            ggml::gaudi::gaudi_host_unmap((void *) (uintptr_t) base);
            free((void *) (uintptr_t) base);
        } else if (scal_buff != nullptr) {
            // h700: a global_hbm allocation is freed through scal, not hlthunk.
            if (scal_ops != nullptr) {
                scal_ops->free(scal_buff);
            }
        } else if (handle) {
            // unmap before free: the driver rejects HL_MEM_FREE on a mapped
            // handle ("handle N is mapped, cannot free") and the allocation
            // then survives until fd close — a real leak for any process
            // that cycles buffers (model reloads, graph re-allocs)
            hlthunk_memory_unmap(fd, base);
            hlthunk_device_memory_free(fd, handle);
        }
    }

    static ggml_backend_gaudi_buffer_impl * from_buffer(ggml_backend_buffer_t buffer) {
        return (ggml_backend_gaudi_buffer_impl *) buffer->context;
    }

    static void free_buffer(ggml_backend_buffer_t buffer) {
        // D6: a freed buffer's activation/plane ranges and the tensor objects
        // it held are gone; invalidate every record anchored on/overlapping it
        // and bump the epoch before the memory is released.
        auto * impl = from_buffer(buffer);
        impl->notify_buffer_free(buffer);
        // D17: release the repack planes this buffer's tensors own, then retry
        // the arena release — the model buffers are usually freed after the
        // backend context, so this is the point where the arena's last
        // references go. The extras are owned by this buffer (init_tensor), so
        // every entry here belongs to this buffer's tensors.
        if (!impl->host && impl->arena != nullptr) {
            for (auto & ex : impl->extras) {
                gaudi_repack_extra_clear(*impl->arena, *ex);
            }
            impl->extras.clear();
            release_fd_arena(*impl->arena, impl->fd);
        }
        delete impl;
    }

    static void * get_base(ggml_backend_buffer_t buffer) { return (void *) (uintptr_t) from_buffer(buffer)->base; }

    static enum ggml_status init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
        // D17: every tensor in a DEVICE buffer gets one owned repack slot; the
        // buffer impl's extras vector owns it and tensor->extra points at it.
        //
        // The COMPUTE-usage gate is the same distinction ggml-cuda's
        // init_tensor makes (quantized weights vs. activations). It is load
        // bearing here: compute buffers are re-initialised for every graph —
        // llama.cpp re-creates the tensor objects each token — so a slot there
        // would leak one entry per tensor per token. Weights live in ANY/WEIGHTS
        // buffers that are allocated once, and only they are repacked. Host
        // buffers are never repacked (no arena) and are skipped.
        ggml_backend_gaudi_buffer_impl * impl = from_buffer(buffer);
        if (impl->host || impl->arena == nullptr ||
            ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return GGML_STATUS_SUCCESS;
        }
        // init_tensor can run twice for an already-initialised tensor (it is
        // idempotent in ggml); never wrap the same tensor twice.
        if (tensor->extra == nullptr) {
            auto ex = std::make_unique<ggml::gaudi::gaudi_tensor_extra>();
            tensor->extra = ex.get();
            impl->extras.push_back(std::move(ex));
        }
        return GGML_STATUS_SUCCESS;
    }

    static void memset_tensor(ggml_backend_buffer_t buffer,
                              struct ggml_tensor *  tensor,
                              uint8_t               value,
                              size_t                offset,
                              size_t                size) {
        // S20: a deferred pass may still be reading or writing this range
        gaudi_drain_for_range_locked(from_buffer(buffer)->fd, (uint64_t) tensor->data + offset, size);
        // D6: a written range invalidates cached activations/planes it touches.
        from_buffer(buffer)->notify_tensor_write(buffer, tensor, offset, size);
        if (from_buffer(buffer)->host) {
            memset((char *) tensor->data + offset, value, size);
        } else {
            // H3: zero-fill via the same mapped-host staging the copies use
            uint8_t * staging = (uint8_t *) malloc(size);
            if (staging != nullptr) {
                memset(staging, value, size);
                ggml::gaudi::gaudi_session_copy_h2d(from_buffer(buffer)->fd, (uint64_t) tensor->data + offset, staging, size);
                free(staging);
            }
        }
    }

    static void set_tensor(ggml_backend_buffer_t buffer,
                           struct ggml_tensor *  tensor,
                           const void *          data,
                           size_t                offset,
                           size_t                size) {
        // S20: the host is about to overwrite this range; a deferred pass that
        // still touches it must finish first (see launcher_drain_for_range).
        gaudi_drain_for_range_locked(from_buffer(buffer)->fd, (uint64_t) tensor->data + offset, size);
        // D6: graph-input leaves and CPU-split writes arrive through this
        // vtable; invalidate any cached activation/plane range they touch.
        from_buffer(buffer)->notify_tensor_write(buffer, tensor, offset, size);
        if (from_buffer(buffer)->host) {
            memcpy((char *) tensor->data + offset, data, size);
        } else {
            // H3 A5: real LIN_DMA submission over a user-owned PDMA channel
            // (design-notes §6.3); on the CI stub the Tier-2 interpreter
            // performs the same copy, so both worlds share one path
            ggml::gaudi::gaudi_session_copy_h2d(from_buffer(buffer)->fd, (uint64_t) tensor->data + offset, data, size);
        }
        if (q8_trace_on()) {
            GGML_LOG_INFO("ggml-gaudi: set_tensor: %s (%s) host %d offset %zu size %zu\n", tensor->name,
                          ggml_op_name(tensor->op), (int) from_buffer(buffer)->host, offset, size);
        }
        // a rewritten tensor invalidates any K5 weight repack made from it
        if (!from_buffer(buffer)->host && from_buffer(buffer)->arena != nullptr) {
            gaudi_gemv_repack_forget(*from_buffer(buffer)->arena, tensor);
            // h1403: every write invalidates an F8_E4M3 weight's fp8_143 plane;
            // a full rewrite rebuilds it below.
            if (tensor->type == GGML_TYPE_F8_E4M3) {
                ggml::gaudi::fp8_plane_forget(*from_buffer(buffer)->arena, tensor);
            }
            // h1363: with GGML_GAUDI_Q4_F16_COPY on, build the resident f16
            // copy here, from the bytes that just arrived on the host (never
            // inside dispatch), behind a size threshold and a free-memory
            // check. Any failure leaves the tensor without a copy and continues
            // on the existing path; at most one warning is printed per process.
            if (ggml::gaudi::q4_f16_copy_knob::instance().enabled() && tensor->type == GGML_TYPE_Q4_0 &&
                tensor->extra != nullptr && data != nullptr && offset == 0 && size == ggml_nbytes(tensor)) {
                ggml::gaudi::f16_plane_spec spec;
                if (ggml::gaudi::f16_plane_spec_of(tensor, &spec) &&
                    spec.bytes >= ggml::gaudi::kQ4F16CopyMinPlaneBytes) {
                    size_t free_bytes  = 0;
                    size_t total_bytes = 0;
                    ggml_gaudi_device_memory(from_buffer(buffer)->fd, &free_bytes, &total_bytes);
                    bool copy_failed = false;
                    // h1364b: the TPC builder also holds the blk128 planes on
                    // the device (same byte volume as the original Q4_0).
                    size_t need_bytes = spec.bytes + ggml::gaudi::kQ4F16CopyMemoryMarginBytes;
                    if (ggml::gaudi::q4_f16_tpc_knob::instance().enabled()) {
                        need_bytes += ggml::gaudi::f16_plane_blk128_bytes(spec.n, spec.k);
                    }
                    if (free_bytes < need_bytes) {
                        copy_failed = true;
                    } else {
                        // Design S: the device's launch slot guards weight-plane
                        // builds too, so a pre-context load hook and a context's
                        // deferred pass cannot race the same launcher/SRAM.
                        bool materialised = false;
                        with_gaudi_launch_lock_for_fd(
                            from_buffer(buffer)->fd, [&]() {
                                materialised = ggml::gaudi::f16_plane_materialise(
                                                   *from_buffer(buffer)->arena, from_buffer(buffer)->fd, tensor,
                                                   data, size,
                                                   ggml_gaudi_load_launcher(from_buffer(buffer)->fd)) != 0;
                            });
                        if (!materialised) {
                            copy_failed = true;
                        }
                    }
                    if (copy_failed) {
                        static bool warned = false;
                        if (!warned) {
                            warned = true;
                            GGML_LOG_WARN("ggml-gaudi: GGML_GAUDI_Q4_F16_COPY: no f16 copy for %s "
                                          "(free memory, host allocation or device build/upload failed); "
                                          "continuing on the existing path\n",
                                          tensor->name);
                        }
                    }
                }
            }
            // h1403 Item 1: with GGML_GAUDI_FP8 on, an F8_E4M3 weight gets the
            // rule-A mapped fp8_143 device plane (same byte size as the weight,
            // MME `abt` sense: the ggml [K,N] K-contiguous image is already that
            // order) plus its f32 [N] row_mult vector (1.0 or 2.0 per row).
            // h1409: the h1404 TPC GEMV N-fastest plane is a SECOND image of
            // the same size, built only with GGML_GAUDI_FP8_TPC_PLANE=1
            // (default OFF: n_tok == 1 runs the MME fp8 claim).
            // h1450 route C: GGML_GAUDI_MOE_SLOT_TPC builds NO plane here. The
            // slot path's fused kernel reads the existing MME expert plane
            // (allocs[0], [n_as][N][K] K-contiguous per row) and its row_mult
            // (allocs[1]) directly, so with the knob on device memory is the
            // same as with it off; only GGML_GAUDI_FP8_TPC_PLANE adds the
            // second N-fastest image.
            // h1407: a contiguous 3-D [K, N, n_expert] expert weight gets the
            // same planes per expert (plane_spec_of accepts it); an m_v
            // view is refused here (its strided layout is not what set_tensor
            // copies) and gets its plane lazily at MUL_MAT_ID dispatch.
            // Built from the host bytes that just arrived; any failure leaves
            // the tensor without a plane and supports_op/claim refuse it.
            if (ggml::gaudi::backend_knobs::instance().fp8() && tensor->type == GGML_TYPE_F8_E4M3 &&
                tensor->extra != nullptr && data != nullptr && offset == 0 && size == ggml_nbytes(tensor)) {
                const bool tpc_plane = ggml::gaudi::backend_knobs::instance().fp8_tpc_plane();
                ggml::gaudi::fp8::plane_spec spec;
                if (ggml::gaudi::fp8::plane_spec_of(tensor, &spec, tpc_plane)) {
                    size_t free_bytes  = 0;
                    size_t total_bytes = 0;
                    ggml_gaudi_device_memory(from_buffer(buffer)->fd, &free_bytes, &total_bytes);
                    const size_t need_bytes = spec.bytes + spec.row_mult_bytes + spec.tpc_bytes +
                                              ggml::gaudi::fp8::kPlaneMemoryMarginBytes;
                    bool plane_failed = free_bytes < need_bytes;
                    if (!plane_failed) {
                        plane_failed = ggml::gaudi::fp8_plane_materialise(*from_buffer(buffer)->arena,
                                                                          from_buffer(buffer)->fd, tensor, data,
                                                                          size, tpc_plane) == 0;
                    }
                    if (plane_failed) {
                        static bool fp8_warned = false;
                        if (!fp8_warned) {
                            fp8_warned = true;
                            GGML_LOG_WARN("ggml-gaudi: GGML_GAUDI_FP8: no fp8_143 plane for %s (free memory, "
                                          "host allocation or device upload failed); the weight keeps its "
                                          "CPU fallback\n",
                                          tensor->name);
                        }
                    }
                }
            }
        }
    }

    static void get_tensor(ggml_backend_buffer_t      buffer,
                           const struct ggml_tensor * tensor,
                           void *                     data,
                           size_t                     offset,
                           size_t                     size) {
        if (q8_trace_on()) {
            // h961/h968: the device VA is the only field that says whether two
            // copies of one CPU split share a contiguous range. It is logged
            // here (not a new knob) so the copy census can certify adjacency
            // from the same run that names every copy.
            GGML_LOG_INFO("ggml-gaudi: get_tensor: %s (%s) offset %zu size %zu va 0x%llx\n", tensor->name,
                          ggml_op_name(tensor->op), offset, size,
                          (unsigned long long) ((uint64_t) tensor->data + offset));
        }
        // S20: reading a range a deferred pass still writes would return stale
        // or half-written bytes; drain it first.
        gaudi_drain_for_range_locked(from_buffer(buffer)->fd, (uint64_t) tensor->data + offset, size);
        if (from_buffer(buffer)->host) {
            memcpy(data, (const char *) tensor->data + offset, size);
        } else {
            ggml::gaudi::gaudi_session_copy_d2h(from_buffer(buffer)->fd, data, (uint64_t) tensor->data + offset, size);
        }
    }

    static void clear(ggml_backend_buffer_t buffer, uint8_t value) {
        ggml_backend_gaudi_buffer_impl * ctx = from_buffer(buffer);
        // S20: the whole buffer is about to be rewritten on the host
        gaudi_drain_for_range_locked(ctx->fd, ctx->base, buffer->size);
        // D6: a clear rewrites the whole buffer range.
        ctx->notify_buffer_clear(buffer);

        if (ctx->host) {
            memset((void *) (uintptr_t) ctx->base, value, buffer->size);
            return;
        }

        // Device buffers can only be written through the staged copy path:
        // gaudi_hlthunk_memset_dev is stub-only, so calling it here left every
        // device buffer uninitialised on the card. The KV cache is the one
        // that matters (llama-kv-cache.cpp:293 clears it at context creation)
        // — uninitialised f16 rows read as Inf/NaN and poison the softmax, so
        // a `-nkvo 0` run produced word salad.
        //
        // Chunked on purpose: lin_dma_copy takes a uint32_t size, and a
        // context-sized KV buffer is already 4 GiB (131072 cells x 16 layers),
        // i.e. exactly one truncation-to-zero away.
        constexpr size_t chunk_max = 8u << 20;
        const size_t chunk = std::min(buffer->size, chunk_max);
        if (chunk == 0) {
            return;
        }
        std::vector<uint8_t> staging(chunk, value);
        for (size_t off = 0; off < buffer->size; off += chunk) {
            const size_t n = std::min(chunk, buffer->size - off);
            if (!ggml::gaudi::gaudi_session_copy_h2d(ctx->fd, ctx->base + off, staging.data(), n)) {
                GGML_LOG_ERROR("ggml-gaudi: device buffer clear failed at +%zu (%zu B)\n", off, n);
                return;
            }
        }
    }

    static const ggml_backend_buffer_i iface;
};

const ggml_backend_buffer_i ggml_backend_gaudi_buffer_impl::iface = {
    /* .free_buffer     = */ ggml_backend_gaudi_buffer_impl::free_buffer,
    /* .get_base        = */ ggml_backend_gaudi_buffer_impl::get_base,
    /* .init_tensor     = */ ggml_backend_gaudi_buffer_impl::init_tensor,
    /* .memset_tensor   = */ ggml_backend_gaudi_buffer_impl::memset_tensor,
    /* .set_tensor      = */ ggml_backend_gaudi_buffer_impl::set_tensor,
    /* .get_tensor      = */ ggml_backend_gaudi_buffer_impl::get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,  // fall back to the generic set/get path
    /* .clear           = */ ggml_backend_gaudi_buffer_impl::clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// gaudi device buffer type
//
// Self-contained like the registry: the ggml_backend_buffer_type is a member
// wired to this object in the constructor (context = this), and the accessors
// are static members. One instance per device, held by unique_ptr so the
// self-pointer stays stable.
struct ggml_backend_gaudi_buffer_type_impl {
    const int32_t            device;
    const std::string        name;
    ggml_backend_buffer_type buft;  // handed out as a non-const handle, so not const

    ggml_backend_gaudi_buffer_type_impl(int32_t device, ggml_backend_dev_t dev) :
        device(device),
        name(GGML_GAUDI_NAME + std::to_string(device)),
        buft(ggml_backend_buffer_type{ /* .iface   = */ iface,
                                       /* .device   = */ dev,
                                       /* .context = */ this }) {}

    static ggml_backend_gaudi_buffer_type_impl * from_buft(ggml_backend_buffer_type_t buft) {
        return (ggml_backend_gaudi_buffer_type_impl *) buft->context;
    }

    static bool is_gaudi(ggml_backend_buffer_type_t buft) { return buft->iface.get_name == get_name; }

    static const char * get_name(ggml_backend_buffer_type_t buft) { return from_buft(buft)->name.c_str(); }

    static size_t get_alignment(ggml_backend_buffer_type_t buft) {
        GGML_UNUSED(buft);

        return GGML_GAUDI_BUFFER_ALIGNMENT;
    }

    static size_t get_max_size(ggml_backend_buffer_type_t buft) {
        GGML_UNUSED(buft);

        return device_max_alloc_bytes();
    }

    static ggml_backend_buffer_t alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
        ggml_backend_gaudi_buffer_type_impl * type = from_buft(buft);

        size = GGML_PAD(size, GGML_GAUDI_BUFFER_ALIGNMENT);
        if (size == 0) {
            size = GGML_GAUDI_BUFFER_ALIGNMENT;
        }

        // one hlthunk allocation per ggml_backend_buffer (design-notes §3);
        // seam-on, one scal global_hbm allocation instead (h700)
        int                            fd      = ggml_gaudi_device_fd(type->device);
        ggml::gaudi::scal_operands *   scal    = ggml_gaudi_device_scal(type->device);
        uint64_t                       handle  = 0;
        uint64_t                       base    = 0;
        void *                         scal_buff = nullptr;
        if (scal != nullptr) {
            scal_buff = scal->alloc(ggml::gaudi::scal_operands::pool::global_hbm, size, &base, "operands");
            if (scal_buff == nullptr || base == 0) {
                GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: scal global_hbm alloc failed\n", __func__,
                               size / 1024.0 / 1024.0, type->device);
                return nullptr;
            }
        } else {
            handle = hlthunk_device_memory_alloc(fd, size, /*page_size*/ 0, /*contiguous*/ true, /*shared*/ false);
            if (handle == 0) {
                GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: hlthunk_device_memory_alloc failed\n", __func__,
                               size / 1024.0 / 1024.0, type->device);
                return nullptr;
            }

            base = hlthunk_device_memory_map(fd, handle, /*hint_addr*/ 0);
            if (base == 0) {
                GGML_LOG_ERROR("%s: mapping device allocation on device %d failed\n", __func__, type->device);
                hlthunk_device_memory_free(fd, handle);
                return nullptr;
            }
        }
        if (q8_trace_on()) {
            GGML_LOG_INFO("ggml-gaudi: device buffer alloc: %.2f MiB at 0x%llx\n", size / 1024.0 / 1024.0,
                          (unsigned long long) base);
        }

        std::vector<ggml::gaudi::gaudi_dispatch_hub *> dev_hubs;
        if (auto * h = ggml_gaudi_device_hub(type->device)) {
            dev_hubs.push_back(h);
        }
        return ggml_backend_buffer_init(buft, ggml_backend_gaudi_buffer_impl::iface,
                                        new ggml_backend_gaudi_buffer_impl(
                                            fd, handle, base, false, ggml_gaudi_device_repack(type->device), scal,
                                            scal_buff, std::move(dev_hubs)),
                                        size);
    }

    static const ggml_backend_buffer_type_i iface;

    // buffer type for a given device index (one instance per device)
    static ggml_backend_buffer_type_t get(int32_t device) {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);

        if (device >= ggml_backend_gaudi_get_device_count()) {
            return nullptr;
        }

        static std::array<std::unique_ptr<ggml_backend_gaudi_buffer_type_impl>, GGML_GAUDI_MAX_DEVICES> types;

        if (!types[0]) {
            for (int32_t i = 0; i < ggml_gaudi_info().device_count; i++) {
                types[i] = std::make_unique<ggml_backend_gaudi_buffer_type_impl>(
                    i, ggml_backend_reg_dev_get(ggml_backend_gaudi_reg(), i));
            }
        }

        return &types[device]->buft;
    }
};

const ggml_backend_buffer_type_i ggml_backend_gaudi_buffer_type_impl::iface = {
    /* .get_name            = */ ggml_backend_gaudi_buffer_type_impl::get_name,
    /* .alloc_buffer        = */ ggml_backend_gaudi_buffer_type_impl::alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_gaudi_buffer_type_impl::get_alignment,
    /* .get_max_size        = */ ggml_backend_gaudi_buffer_type_impl::get_max_size,
    /* .get_alloc_size      = */ NULL,  // defaults to ggml_nbytes
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,  // defaults to false
};

// gaudi host buffer type — stateless singleton (context stays nullptr)
struct ggml_backend_gaudi_host_buffer_type {
    static const char * get_name(ggml_backend_buffer_type_t buft) {
        GGML_UNUSED(buft);

        return GGML_GAUDI_NAME " Host";
    }

    static ggml_backend_buffer_t alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
        // host staging: plain host memory; hlthunk_host_memory_map (pinning it
        // into the device MMU) starts mattering when the device reads it (H3+).
        //
        // The base MUST be aligned to get_alignment(): ggml's tallocr starts
        // its offset at aligned_offset(base, 0, align), and a malloc'd base
        // (16-byte aligned) silently eats up to alignment-1 bytes that the
        // loader's size computation did not account for. Card evidence: a
        // `-ngl 0` run aborted in ggml_tallocr_alloc on blk.15.ffn_up.weight,
        // 2240 bytes short, because the CPU-side tensors live in THIS buffer
        // type once a Gaudi device is present.
        void * host_ptr = nullptr;
        if (posix_memalign(&host_ptr, GGML_GAUDI_BUFFER_ALIGNMENT, size) != 0) {
            host_ptr = nullptr;
        }
        if (host_ptr == nullptr) {
            GGML_LOG_ERROR("%s: allocating %.2f MiB: malloc failed\n", __func__, size / 1024.0 / 1024.0);
            return nullptr;
        }
        if (q8_trace_on()) {
            GGML_LOG_INFO("ggml-gaudi: host buffer alloc: %.2f MiB at %p\n", size / 1024.0 / 1024.0, host_ptr);
        }

        return ggml_backend_buffer_init(
            buft, ggml_backend_gaudi_buffer_impl::iface,
            new ggml_backend_gaudi_buffer_impl(/*fd*/ -1, /*handle*/ 0, (uint64_t) host_ptr, true, nullptr, nullptr,
                                               nullptr, ggml_gaudi_device_hubs_all()),
            size);
    }

    static size_t get_alignment(ggml_backend_buffer_type_t buft) {
        GGML_UNUSED(buft);

        return GGML_GAUDI_BUFFER_ALIGNMENT;
    }

    static bool is_host(ggml_backend_buffer_type_t buft) {
        GGML_UNUSED(buft);

        return true;
    }

    static const ggml_backend_buffer_type_i iface;

    static ggml_backend_buffer_type_t get() {
        static ggml_backend_buffer_type buft = {
            /* .iface   = */ iface,
            /* .device   = */ nullptr,
            /* .context = */ nullptr,
        };

        return &buft;
    }
};

const ggml_backend_buffer_type_i ggml_backend_gaudi_host_buffer_type::iface = {
    /* .get_name            = */ ggml_backend_gaudi_host_buffer_type::get_name,
    /* .alloc_buffer        = */ ggml_backend_gaudi_host_buffer_type::alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_gaudi_host_buffer_type::get_alignment,
    /* .get_max_size        = */ NULL,  // defaults to SIZE_MAX
    /* .get_alloc_size      = */ NULL,  // defaults to ggml_nbytes
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_gaudi_host_buffer_type::is_host,
};

// backend
//
// Self-contained like the device and registry below: the ggml_backend is a
// member wired to this object in the constructor, and the backend accessors
// are static members — in-class bodies are complete-class context, so no
// declaration-order gymnastics. The context owns the launcher (design-notes
// §1); the compute/copy streams join it with the H3 hlthunk loader.

static ggml_guid_t ggml_backend_gaudi_guid() {
    static ggml_guid guid = { 0x6f, 0x43, 0xa7, 0x11, 0xe2, 0x58, 0x4c, 0x8b,
                              0xa5, 0xd0, 0x37, 0x9e, 0x6b, 0x21, 0xc4, 0xf8 };
    return &guid;
}

#if defined(GGML_GAUDI_PROFILING)
// h499: the CPU-split island (SCALE + GET_ROWS + CPY) has no op row and no
// Gaudi pass: the profiler records Gaudi dispatches only, and a scheduler
// split that ran on the CPU carries nothing. The only host interval around it
// is the gap between two Gaudi graph_compute calls. Stamp that interval:
//
//   graph_compute entry/exit -> the next entry emits a `gap` row whose dur is
//     entry - previous exit, i.e. the split(s) that ran in between.
//   get_tensor_async         -> llama.cpp reads the row's logits through the
//     owning backend once per decode, after the scheduler has run the token's
//     splits; that read is the only token boundary the backend can observe.
//     Emit the token's summed internal gaps as a `token` row.
//
// A `gap` row is RAW: S20 keeps the previous pass running while the host
// builds the next split, so part of the interval is device execution no host
// wait covers. The `pass` rows in the same profile are the bracket -- a
// consumer subtracts their union per gap (tools/cpu_split_price.py) -- and the
// `sync` rows measure the drains the scheduler forced between splits. c = 1 on
// a gap row marks the cross-token gap, excluded from the token sum so the
// sampler/token boundary is never charged to the island.
struct split_gap_state {
    double last_exit     = -1.0;  // profiler us at the previous graph_compute exit
    double token_t0      = 0.0;   // profiler us at the token's first internal gap
    double token_sum     = 0.0;   // raw us of this token's internal gaps
    long   token_gaps    = 0;
    long   gap_index     = 0;
    bool   boundary_next = false;  // the next gap crosses a token boundary

    void on_entry() {
        ggml::gaudi::profiler & p = ggml::gaudi::profiler::get();
        if (!p.on()) {
            return;  // profiling build with GGML_GAUDI_PROFILE unset: one branch
        }
        const double t = p.now_us();
        if (last_exit < 0.0) {
            return;  // first graph: no interval yet
        }
        const double gap = t - last_exit;
        p.emit("gap", "cpu_split", last_exit, gap, gap_index, 0, boundary_next ? 1 : 0);
        if (boundary_next) {
            boundary_next = false;  // the token boundary's own gap is not the island
        } else {
            if (token_gaps == 0) {
                token_t0 = last_exit;
            }
            token_sum += gap;
            token_gaps++;
        }
        gap_index++;
    }

    void on_exit() {
        ggml::gaudi::profiler & p = ggml::gaudi::profiler::get();
        if (!p.on()) {
            return;
        }
        last_exit = p.now_us();
    }

    void on_token_boundary() {
        ggml::gaudi::profiler & p = ggml::gaudi::profiler::get();
        if (!p.on()) {
            return;
        }
        if (token_gaps > 0) {
            p.emit("token", "cpu_split", token_t0, token_sum, token_gaps, gap_index, 0);
        }
        token_t0      = 0.0;
        token_sum     = 0.0;
        token_gaps    = 0;
        boundary_next = true;
    }
};

// RAII exit stamp: graph_compute has several returns, and every one of them
// must close the interval.
struct split_gap_guard {
    split_gap_state & s;
    explicit split_gap_guard(split_gap_state & st) : s(st) { s.on_entry(); }
    ~split_gap_guard() { s.on_exit(); }
    split_gap_guard(const split_gap_guard &)             = delete;
    split_gap_guard & operator=(const split_gap_guard &) = delete;
};
#endif  // GGML_GAUDI_PROFILING

// ---------------------------------------------------------------------------
// L10 — the prepared pass's key and its exact guard (GGML_GAUDI_PASS_CACHE).
//
// A batch-mode decode graph is one pass, and the pass is a pure function of the
// graph's node list (§ decode-optimizations.md L10): the list decides which
// kernels run, which operands they bind, how the work is partitioned and which
// ordering chunks are emitted. The one per-token value — the pass sequence —
// is not in the CBs at all: every wait chunk reads it from the host-mapped
// args page at run time, so a finished chunk list is reusable across tokens.
//
// The key is a fold over (op, dst address, src addresses) in dispatch order.
// That is measured to be alias-free in decode and to alias on shape in prefill
// (§2.6.1), which is why the key is only a CANDIDATE: the word list it is
// folded from is kept per entry and compared word for word, exactly like
// cb_key_rec. A colliding or under-discriminating key then costs a comparison
// and a miss, never a wrong dependency word. The list carries more than the
// key's three fields — the type, extents and byte strides of every operand and
// the op's scalar parameters — because those are what turn the same addresses
// into a different descriptor (the prefill alias), and they are cheap to fold.
//
// h1369: the fold itself and the word classes live in gaudi-pass-fold.h, so
// the device-free host test pins the reference and fast folds against each
// other word-for-word and hash-for-hash.

static const char * pc_class_name(int c) {
    switch (c) {
        case ggml::gaudi::PC_OP:        return "op";
        case ggml::gaudi::PC_DST_VA:    return "dstVA";
        case ggml::gaudi::PC_DST_TYPE:  return "dstType";
        case ggml::gaudi::PC_DST_NE:    return "dstNE";
        case ggml::gaudi::PC_DST_NB:    return "dstNB";
        case ggml::gaudi::PC_OP_PARAMS: return "opParams";
        case ggml::gaudi::PC_SRC_VA:    return "srcVA";
        case ggml::gaudi::PC_SRC_TYPE:  return "srcType";
        case ggml::gaudi::PC_SRC_NE:    return "srcNE";
        case ggml::gaudi::PC_SRC_NB:    return "srcNB";
        case ggml::gaudi::PC_TERM:      return "terminator";
        default:                        return "length";
    }
}

// h878 item 0 — the key-diff census (GGML_GAUDI_PC_DIFF). PASS_CACHE stays the
// shipped key; this only OBSERVES a second, order-preserving structure key that
// zeroes the volatile classes (dst/src VAs and the op_params words) so that a
// graph whose "shape" recurs can be found and its first differing word named.
// It answers two questions in one arm: what fraction of passes share a
// structure at all (the second falsifier), and which class owns the first
// difference (the first falsifier). It is a diagnostic: it never decides a
// replay and it is off unless the variable is set.
struct pc_diff_state {
    bool     enabled   = false;
    uint64_t graphs    = 0;
    uint64_t new_keys  = 0;
    uint64_t recurring = 0;  // a structure key seen before
    uint64_t identical = 0;  // ... and the whole record matched (a legal store candidate)
    uint64_t length_differs = 0;
    uint64_t diff_hist[ggml::gaudi::PC_CLASS_N] = {};
    uint64_t seen_hist[ggml::gaudi::PC_CLASS_N] = {};  // class of the first difference among ALL recurring
    std::unordered_map<uint64_t, std::vector<uint64_t>> first;  // structure key -> first record
    std::unordered_map<uint64_t, std::vector<uint8_t>>  first_cls;
    size_t   words_held = 0;
    bool     capped    = false;
};
static pc_diff_state g_pc_diff;

static void pc_diff_emit() {
    const pc_diff_state & s = g_pc_diff;
    if (!s.enabled || s.graphs == 0) {
        return;
    }
    fprintf(stderr,
            "[gaudi-pc-diff] --- L10 key diff: %llu graphs, %llu structure keys, %llu recurring"
            " (%.2f %% of graphs), %llu identical record, %llu length differs ---\n",
            (unsigned long long) s.graphs, (unsigned long long) s.new_keys,
            (unsigned long long) s.recurring,
            s.graphs ? 100.0 * (double) s.recurring / (double) s.graphs : 0.0,
            (unsigned long long) s.identical, (unsigned long long) s.length_differs);
    fprintf(stderr, "[gaudi-pc-diff] --- first difference by class:");
    for (int c = 0; c < ggml::gaudi::PC_CLASS_N; c++) {
        if (s.diff_hist[c] != 0) {
            fprintf(stderr, " %s %llu", pc_class_name(c), (unsigned long long) s.diff_hist[c]);
        }
    }
    if (s.length_differs != 0) {
        fprintf(stderr, " length %llu", (unsigned long long) s.length_differs);
    }
    fprintf(stderr, " ---\n");
    if (s.capped) {
        fprintf(stderr, "[gaudi-pc-diff] --- structure table capped; the percentages are over the first %zu records ---\n",
                s.first.size());
    }
}

struct pc_diff_atexit {
    pc_diff_atexit() { atexit(pc_diff_emit); }
} g_pc_diff_atexit;

// Observation only. Called once per graph while PASS_CACHE is on; the arm that
// wants the census also sets PC_DIFF=1 (an empty value, i.e. unset, is off).
static void pc_diff_observe(uint64_t struct_key, const std::vector<uint64_t> & words,
                            const std::vector<uint8_t> & classes) {
    pc_diff_state & s = g_pc_diff;
    if (!s.enabled) {
        return;
    }
    s.graphs++;
    const auto it = s.first.find(struct_key);
    if (it == s.first.end()) {
        s.new_keys++;
        // Cap the table so a long run cannot grow without bound. 240k words is
        // ~2 MiB of records, far more than the 401 passes a token builds.
        if (!s.capped && s.first.size() < 8192 && s.words_held + words.size() < 240000) {
            s.words_held += words.size();
            s.first.emplace(struct_key, words);
            s.first_cls.emplace(struct_key, classes);
        } else {
            s.capped = true;
        }
        return;
    }
    s.recurring++;
    const std::vector<uint64_t> & prev = it->second;
    if (prev.size() != words.size()) {
        s.length_differs++;
        return;
    }
    size_t i = 0;
    while (i < words.size() && prev[i] == words[i]) {
        i++;
    }
    if (i == words.size()) {
        s.identical++;
        return;
    }
    const uint8_t cls = i < classes.size() ? classes[i] : (uint8_t) ggml::gaudi::PC_CLASS_N;
    if (cls < ggml::gaudi::PC_CLASS_N) {
        s.diff_hist[cls]++;
    }
}

// h908: price the per-pass key fold. This is the one L10-side cost that runs on
// every pass even when the cache never stores (h901: the 1B pays it at 0 hits),
// and it is what a cheaper fold would have to beat. Off unless GGML_GAUDI_FOLD_TIME
// is set, so a shipped run pays nothing; the destructor prints the run's total at
// exit, next to the launcher's L10 FINAL line.
namespace {
struct fold_clock {
    double   us = 0.0;
    uint64_t n  = 0;
    ~fold_clock() {
        if (n != 0) {
            fprintf(stderr, "[gaudi-fold] %llu calls, %.1f us total, %.3f us/call\n",
                    (unsigned long long) n, us, us / (double) n);
        }
    }
};
bool fold_time_on() {
    return ggml::gaudi::backend_knobs::instance().fold_time();
}
}  // namespace

static fold_clock g_fold;

struct ggml_backend_gaudi_context {
    const int32_t               device;
    // Design S: the owning device's shared-launcher mutex (borrowed; the
    // device object is process-lifetime). Every launcher access from this
    // context — the whole graph_compute, synchronize(), the buffer drain hooks
    // and the load hook — serializes on it, because every context on the
    // device shares ONE launcher (and with it the SRAM CB arena, SOB slots
    // and SM monitor ids).
    std::recursive_mutex &      launch_mu;
    // Design S: non-null only with GGML_GAUDI_SHARED_LAUNCHER=0 (bisect
    // opt-out), where the context owns the historical private launcher. In
    // the default shared mode the device's launch slot owns the launcher.
    std::shared_ptr<ggml::gaudi::launcher> owned_launcher;
    // Borrowed: the device's shared launcher (default), or owned_launcher.get()
    // in opt-out mode. Never destroyed by the context in shared mode.
    ggml::gaudi::launcher * const launcher;
    // D10: dispatch state this backend owns. It used to be file-scope statics
    // in gaudi-ops.cpp keyed by fd; the first extraction (the scalar-f32 cache)
    // lives here now, dies with the context, and reaches the descriptor
    // builders by reference. See §"Process-global state" in the plans doc.
    ggml::gaudi::gaudi_dispatch_state            dispatch;
    // D17: the owning device's repack arena (borrowed; the device object is
    // process-lifetime). `dispatch.arena` below points at the same object for
    // the descriptor builders.
    ggml::gaudi::gaudi_arena *                   arena;
    // D6: the owning device's invalidation hub (borrowed; device process-
    // lifetime). Attached in the constructor, detached in free() before the
    // dispatch state is destroyed.
    ggml::gaudi::gaudi_dispatch_hub *            hub;
#if defined(GGML_GAUDI_PROFILING)
    // h499: CPU-split inter-call gap bookkeeping (see split_gap_state above).
    split_gap_state                              split_gap;
#endif
    ggml_backend                                 backend;  // handed out as a non-const handle, so not const
    // h1327: read once per context, not on every graph. The values come from
    // backend_knobs, whose constructor ran at device init.
    const bool q8_trace_ = ggml::gaudi::backend_knobs::instance().q8_trace();
    const bool pipeline_ = ggml::gaudi::backend_knobs::instance().pipeline();
    const bool pc_diff_  = ggml::gaudi::backend_knobs::instance().pc_diff();
    // h1369/h1385: the fast L10 key fold (GGML_GAUDI_PASS_KEY_FAST, default ON
    // since h1385, constructor-read; exactly "0" opts out). OFF keeps the
    // reference fold and a fresh per-call vector, so the same-binary A/B
    // compares the whole change.
    const bool pass_key_fast_ = ggml::gaudi::backend_knobs::instance().pass_key_fast();
    // h1369: the fast fold's reusable word scratch (per backend context, so no
    // per-pass allocation and no cross-graph state: every call overwrites it
    // from index 0 with that graph's exact word list).
    std::vector<uint64_t> pass_words_scratch_;
    // h1396 P1: one-shot cooldown after model load, before this process's
    // first graph compute (GGML_GAUDI_Q4_F16_LOAD_COOLDOWN_MS). Read once in
    // this ctor; 0 = off (unset / empty / non-positive / non-numeric).
    int q4_f16_load_cooldown_ms_ = 0;

    explicit ggml_backend_gaudi_context(int32_t device) :
        device(device),
        launch_mu(gaudi_device_launch_mu_for_device(device)),
        owned_launcher(gaudi_context_make_owned_launcher(device)),
        launcher(gaudi_context_bind_launcher(device, owned_launcher)),
        dispatch(),
        arena(ggml_gaudi_device_repack(device)),
        hub(ggml_gaudi_device_hub(device)),
        backend(ggml_backend{ /* .guid      = */ ggml_backend_gaudi_guid(),
                              /* .interface = */ iface,
                              /* .device    = */ ggml_backend_reg_dev_get(ggml_backend_gaudi_reg(), device),
                              /* .context   = */ this }) {
        // D17: the arena lives on the device object and is shared by every
        // context on the device, so it may not be released while any of them is
        // alive. The descriptor builders reach it through the dispatch state.
        dispatch.arena = arena;
        if (arena != nullptr) {
            gaudi_context_acquire(*arena);
        }
        // D6: the device's buffer hooks invalidate this context's cache on
        // host/CPU writes and buffer frees.
        if (hub != nullptr) {
            hub->attach(dispatch);
        }
        // h1327: build the process knob tables here, at device init, instead of
        // on the first node the graph computes (or the first op, for the ops
        // table). Every value is then a plain member read.
        (void) ggml::gaudi::backend_knobs::instance();
        (void) ggml::gaudi::ops_knobs::instance();
        (void) ggml::gaudi::q4_f16_copy_knob::instance();
        (void) ggml::gaudi::q4_f16_tpc_knob::instance();
        (void) ggml::gaudi::q4_f16_load_mode_knob::instance();
        q4_f16_load_cooldown_ms_ = ggml::gaudi::q4_f16_load_cooldown_ms_parse(
            ggml::gaudi::knob_getenv("GGML_GAUDI_Q4_F16_LOAD_COOLDOWN_MS"));
        // Design S: the load-launcher map already points at this context's
        // launcher — gaudi_shared_launcher_for_device() published the shared
        // one under its slot lock, and the opt-out path registered its own in
        // gaudi_context_make_owned_launcher().
        ggml::gaudi::ops_knobs::instance().report();
        // h878: the census rides on the same record; it never decides a replay.
        g_pc_diff.enabled = pc_diff_;
        if (owned_launcher == nullptr) {
            gaudi_shared_context_add_ref(device);
        }
    }

    static ggml_backend_gaudi_context * from_backend(ggml_backend_t backend) {
        return (ggml_backend_gaudi_context *) backend->context;
    }

    static const char * get_name(ggml_backend_t backend) {
        GGML_UNUSED(backend);

        return GGML_GAUDI_NAME;
    }

    static void free(ggml_backend_t backend) {
        // S4/S5 instrumentation, now reachable from the backend path too: with
        // GGML_GAUDI_LAUNCH_TIMING=1 this prints the per-launch split
        // (build / stage / compute + the session attributions) at teardown,
        // which is how the k-independent fixed cost per run gets attributed
        // (h4-notes §25 consequence 3). dump() self-guards on the env var.
        ggml::gaudi::timing::get().dump("gaudi backend");

        // h272/D17: the context's dispatch caches hold VAs into the per-fd
        // repack arena. Forget them before the arena they point into is freed
        // (scalar_f32 and blk128 planes used to be file-scope / function-local
        // and outlived the context; they now live on the dispatch state).
        ggml_backend_gaudi_context * ctx = from_backend(backend);
        const int                    fd  = ggml_gaudi_device_fd(ctx->device);

        // Design S: serialize the teardown with every other context on this
        // device. Freeing a context does NOT drop the shared launcher while
        // other contexts are still alive (so a later weight load cannot spawn
        // a second private launcher). When the LAST context on the device is
        // freed, the shared launcher is destroyed below before `delete ctx`
        // leaves the lock, so the next non-overlapping context gets a fresh
        // arena and L10 table exactly as with per-context launchers. Only the
        // opt-out private launcher unregisters from the load map here.
        std::lock_guard<std::recursive_mutex> launch_lock(ctx->launch_mu);
        const bool shared_mode = (ctx->owned_launcher == nullptr);
        ggml_backend_gaudi_device_impl * dev_impl = gaudi_device_impl_for_device(ctx->device);
        if (!shared_mode) {
            ggml_gaudi_unregister_load_launcher(fd, ctx->launcher);
        }

        // h272: end_graph() is not a guaranteed drain, so drain explicitly
        // before any arena VA is dropped.
        if (ctx->launcher != nullptr) {
            ctx->launcher->synchronize();
        }

        // D6: detach from the device hub first, then drop every record and
        // bump the epoch before the dispatch state is destroyed.
        if (ctx->hub != nullptr) {
            ctx->hub->detach(ctx->dispatch);
        }
        gaudi_quant_cache_clear(ctx->dispatch);

        ctx->dispatch.blk128_act.clear();
        ctx->dispatch.scalar_f32.clear();
        ctx->dispatch.mxfp4_lut.clear();
        ctx->dispatch.iq4_xs_lut.clear();
        ctx->dispatch.rope_dirs.clear();
        ctx->dispatch.rope_tabs.clear();
        ctx->dispatch.rms_scale_consts.clear();
        ctx->dispatch.conv_weights.clear();  // h1479 L3: decode conv weight plane
        ctx->dispatch.conv_dirs.clear();     // h1479 L3: decode conv direction table
        ctx->dispatch.conv_silu_dirs.clear(); // fused conv+SiLU direction table

        // Drop this context's claim on the shared arena first; the arena is
        // only freed when it was the last context and no weight repack still
        // points into it.
        if (ctx->arena != nullptr) {
            gaudi_context_release(*ctx->arena);
            release_fd_arena(*ctx->arena, fd);
        }

        if (shared_mode) {
            gaudi_shared_context_release_ref(dev_impl, fd, ctx->launcher);
        }
        delete ctx;
    }

    static void set_tensor_async(ggml_backend_t       backend,
                                 struct ggml_tensor * tensor,
                                 const void *         data,
                                 size_t               offset,
                                 size_t               size) {
        GGML_UNUSED(backend);

        // Route through the buffer vtable, not straight memcpy: a tensor in a
        // GAUDI buffer needs the LIN_DMA copy, only the host buffer is plain
        // memory. The H0 form memcpy'd unconditionally, which is a host
        // read/write at a device VA the moment a claimed op leaves a tensor on
        // the device (card evidence: llama_context::decode's logits read
        // SIGSEGV'd in memcpy once a batched prefill MUL_MAT ran on GAUDI).
        ggml_backend_tensor_set(tensor, data, offset, size);
    }

    static void get_tensor_async(ggml_backend_t             backend,
                                 const struct ggml_tensor * tensor,
                                 void *                     data,
                                 size_t                     offset,
                                 size_t                     size) {
        // h1359 Item 0(b): llama.cpp reads the output row through the owning
        // backend once per decode, after the scheduler has run the token's
        // splits -- the one token boundary this backend observes. Drop the D6
        // records (harmless when the cross-split knob is off: the map is
        // already empty at every graph_compute entry).
        gaudi_quant_cache_clear(from_backend(backend)->dispatch);
#if defined(GGML_GAUDI_PROFILING)
        // h499: llama.cpp reads the row's logits through the owning backend
        // once per decode, after the scheduler has run the token's splits.
        // This read is the only per-token boundary the backend can observe;
        // emit the token's summed internal gaps before the drain below. (If a
        // load mode skips the read, no `token` row appears -- the consumer
        // falls back to the S-consecutive-`graph`-row window rule.)
        from_backend(backend)->split_gap.on_token_boundary();
#endif
        // the graph drains at the end of graph_compute, but a pipelined launch
        // may still be in flight when a caller reads mid-flight: drain first
        synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    }

    static void synchronize(ggml_backend_t backend) {
        // h499: the scheduler drains a split's async work here before reusing
        // its buffers, so a wait forced between two Gaudi splits lands inside
        // their inter-call gap. Emit it as its own kind so that gap's host
        // time can be separated from the drain (the bracket).
        GGML_GAUDI_PROF_SPAN(prof_sync, "sync", "drain", -1, -1, -1);
        ggml_backend_gaudi_context * ctx = from_backend(backend);
        if (ctx->launcher != nullptr) {
            // Design S: drain only while holding the device's launch slot;
            // recursive so a synchronize() from inside graph_compute (error
            // paths) or get_tensor_async nesting works.
            std::lock_guard<std::recursive_mutex> launch_lock(ctx->launch_mu);
            ctx->launcher->synchronize();
        }
    }

    static enum ggml_status graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
        ggml_backend_gaudi_context * ctx = from_backend(backend);
        // Design S: one graph at a time per device. The shared launcher's
        // SRAM CB arena, SOB slots and monitor ids are chip-wide; holding the
        // device launch mutex for the whole graph (L10 replay, global holds in
        // gaudi-ops.cpp and end_graph() included) makes concurrent contexts
        // execute strictly sequentially, exactly as the single-context path
        // was designed to.
        std::lock_guard<std::recursive_mutex> launch_lock(ctx->launch_mu);
        // h1396 P1: one-shot load cooldown (GGML_GAUDI_Q4_F16_LOAD_COOLDOWN_MS,
        // parsed once in the context ctor) before this process's first graph
        // compute — the thermal/clock isolation arm for the h1364b decode gap.
        // std::call_once makes it one sleep per process across contexts.
        if (ctx->q4_f16_load_cooldown_ms_ > 0) {
            static std::once_flag cooldown_once;
            std::call_once(cooldown_once, [ms = ctx->q4_f16_load_cooldown_ms_] {
                GGML_LOG_INFO("ggml-gaudi: Q4_F16_LOAD_COOLDOWN_MS: sleeping %d ms before first graph compute\n",
                              ms);
                std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            });
        }
        const bool trace = ctx->q8_trace_;
        // h1256: the ONE `[gaudi-knobs]` line, emitted at the end of the first
        // graph_compute (RAII covers every return). It fires after the node loop
        // has run the dispatch-site parsers, so the line names knobs that a
        // pre-graph print could not (the plan's trap); it is still before the
        // host emits any generated text, so it cannot interleave. Idempotent.
        struct knob_emit_guard {
            ~knob_emit_guard() { ggml::gaudi::knob_emit(); }
        } knob_guard;
        // h1136: GGML_GAUDI_HOST_CPU_TIMER. RAII: entry closes the previous
        // inter-graph island interval (h499's gap) and opens the in-graph CPU
        // bracket; every return path closes it. Inert (one cached branch) when
        // the knob is unset. The CPU-island attention split is rejected from
        // this backend (:2086), so it runs on the CPU backend *between* two
        // calls and lands in the island bracket, not here.
        ggml::gaudi::hostcpu::graph_guard host_cpu_guard;
#if defined(GGML_GAUDI_PROFILING)
        // h499: stamp entry here and exit at every return (RAII); the next
        // entry emits the gap, i.e. the CPU split(s) that ran between two
        // Gaudi passes. Constructed before the graph span so the graph row
        // (including any per-graph print) is inside [entry, exit], not in the
        // gap. Passive: reads the clock only, adds no wait.
        split_gap_guard gap_guard(ctx->split_gap);
#endif
        // whole-model profile: this span is the backend's share of a token;
        // everything between two of them is host-side llama.cpp (scheduler,
        // CPU-side ops, copies between splits, sampler). GGML_GAUDI_PROFILE.
        GGML_GAUDI_PROF_SPAN(prof_graph, "graph", "gaudi", -1, -1, -1);
        // D6: tensor pointers identify values only inside one logical graph
        // (the llama.cpp build context and the graph allocator reuse tensor
        // objects between tokens). The shipped form drops the cache here, at
        // every graph_compute entry; with GGML_GAUDI_D6_ACROSS_SPLITS the
        // records persist across the Gaudi splits of one decode token and are
        // invalidated per activation by the producer op's dispatch
        // (ggml_gaudi_compute_forward), on a pass-cache replay hit (below) and
        // at get_tensor_async (the one per-decode boundary this backend sees).
        gaudi_quant_cache_graph_entry(ctx->dispatch);
        // h1355: the fused route's per-graph slot counter (two scratch slots,
        // alternating); like the D6 key it is per-graph and nothing else.
        ctx->dispatch.fused_in_graph = 0;
        // h1458: the Q4_0 slot lane's two alternating activation scratch slots,
        // keyed on the same per-graph node order.
        ctx->dispatch.moe_slot_quant_in_graph = 0;
        // h275: build the blk128 weight planes at graph entry rather than on the
        // first decode MUL_MAT, which charged the one-time repack to llama-cli's
        // Generation window. Every graph is walked: the warmup split carries only
        // 3 of the 112 Q4_0 weights. The repack cache makes repeats free, and
        // the walker is a no-op unless the opt-in seam and a real device arm it.
        ggml::gaudi::gaudi_q4_0_blk128_prewarm(*ctx->arena, *ctx->launcher, cgraph);

        // h935: announce this graph's shape. Unconditional, unlike the replay
        // cache hook below -- the decode partition policy reads it on every
        // quantized GEMV dispatch, including graphs that never replay. The
        // default launcher body is a no-op, so the mock is unchanged.
        ctx->launcher->graph_begin((int32_t) cgraph->n_nodes);

        // L10: a prepared pass. On a verified hit the launcher submits the pass
        // the previous token's build left behind; the node loop (and the whole
        // per-partition plan) is skipped. A miss falls through to the shipped
        // build and the store below keeps its single flush.
        //
        // h1188: a GGML_OP_FILL (the recurrent-state zero-init, emitted by
        // `build_rs` for every 27B decode graph) is a host buffer write, not a
        // launcher descriptor, so it is not in the chunk list a prepared pass
        // carries. It is now RECORDED: the build notes each fill against the
        // pass it precedes (pass_cache_note_fill below) and the launcher
        // re-issues it at that point on a replay. The destination is validated
        // by the word record, which already folds the fill node's `data` -- a
        // moved buffer changes the words and the entry never replays. So the
        // h1187 bypass that disabled the cache for any FILL-bearing graph is
        // gone and L10 is back on the 27B.
        const bool            pass_cache    = ctx->launcher->pass_cache_on();
        const bool            pass_key_fast = ctx->pass_key_fast_;
        // h1451 Stage B: the per-graph fused router-chain plan. Built once here
        // and shared by the pass-cache fold and the node loop, so the folded
        // node selection (absorbed SUM_ROWS / CLAMP nodes left out) and the
        // dispatch (the DIV node launches ggml_router_norm_f32_exact) always
        // agree. Empty unless both router knobs are on and the device is
        // usable; the default path scans nothing and allocates nothing.
        const ggml::gaudi::router_chain_plan router_plan = ggml::gaudi::build_router_chain_plan(
            cgraph->nodes, cgraph->n_nodes,
            ggml::gaudi::router_norm_fused_armed() && ctx->launcher->device_fd() >= 0);
        // h1369: the fast fold reuses one per-context scratch vector (no
        // per-pass allocation); the reference arm keeps a fresh vector per
        // call so the same-binary A/B compares the whole change.
        std::vector<uint64_t> pass_words_local;
        std::vector<uint64_t> & pass_words = pass_key_fast ? ctx->pass_words_scratch_ : pass_words_local;
        uint64_t              pass_key     = 0;
        // h1406: a graph with a dispatched MUL_MAT_ID has a launch list that
        // depends on the ids VALUES while the fold below is content-blind.
        // Such a graph must never replay a stored pass (built for other ids)
        // and must never store one (the end-of-graph site refuses with
        // pass_cache_refused_moe_ids). Dense graphs are unchanged.
        bool graph_content_dependent = false;
        if (pass_cache) {
            ctx->launcher->pass_cache_graph_begin();
            graph_content_dependent =
                ggml::gaudi::gaudi_pass_graph_content_dependent(cgraph->nodes, cgraph->n_nodes, &router_plan);
            if (!graph_content_dependent) {
                // h878 item 0: the key-diff census rides on the same record and
                // never decides a replay. Off unless GGML_GAUDI_PC_DIFF is set.
                const bool pc_diff = ctx->pc_diff_;
                std::vector<uint8_t> pass_classes;
                uint64_t             pass_struct_key = 0;
                auto                 fold_one = [&]() {
                    if (pass_key_fast) {
                        return pc_diff ? ggml::gaudi::gaudi_pass_words_fast(cgraph->nodes, cgraph->n_nodes, pass_words,
                                                                            &pass_classes, &pass_struct_key,
                                                                            &router_plan)
                                       : ggml::gaudi::gaudi_pass_words_fast(cgraph->nodes, cgraph->n_nodes, pass_words,
                                                                            nullptr, nullptr, &router_plan);
                    }
                    return pc_diff ? ggml::gaudi::gaudi_pass_words(cgraph->nodes, cgraph->n_nodes, pass_words,
                                                                   &pass_classes, &pass_struct_key, &router_plan)
                                   : ggml::gaudi::gaudi_pass_words(cgraph->nodes, cgraph->n_nodes, pass_words,
                                                                   nullptr, nullptr, &router_plan);
                };
                if (fold_time_on()) {
                    const auto t0 = std::chrono::steady_clock::now();
                    pass_key      = fold_one();
                    g_fold.us += std::chrono::duration<double, std::micro>(
                                     std::chrono::steady_clock::now() - t0).count();
                    g_fold.n++;
                } else {
                    pass_key = fold_one();
                }
                if (pc_diff) {
                    pc_diff_observe(pass_struct_key, pass_words, pass_classes);
                }
                // L10: a hold armed at the boundary cannot cross the loop we skip. D4, V+K,
                // the GDN block, the L8 rms_norm hold and the h481 bias hold all have
                // graph-end backstops (the last two via gaudi_gdn_block_flush), so a hold
                // is only armed here for the segment-spanning GDN tower. Fall through to
                // the shipped build then.
                const int replay = gaudi_holds_armed()
                                       ? 1
                                       : ctx->launcher->pass_cache_replay(pass_key, pass_words);
                if (replay == 0) {
                    // h1359 Item 0(b): a replayed pass skips the node loop, so the
                    // host did not see any producer dispatch in this split; the D6
                    // records from an earlier split may name planes this replay
                    // did not refresh. Drop them: a later split of this token that
                    // has to rebuild starts from an empty map and re-quantizes.
                    gaudi_quant_cache_clear(ctx->dispatch);
                    GGML_GAUDI_PROF_SET(prof_graph, 0, -1, -1);
                    GGML_GAUDI_PROF_PRINT();
                    return GGML_STATUS_SUCCESS;
                }
                if (replay < 0) {
                    GGML_LOG_ERROR("%s: prepared pass submission failed\n", __func__);
                    return GGML_STATUS_FAILED;
                }
            }
        }
        long                         launched = 0;
        bool                         graph_has_fill = false;  // h1191: FILL=0 bypass
        bool                         graph_host_fill = false;  // h1191: host-dst fill guard
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: graph_compute: %d node(s)\n", cgraph->n_nodes);
        }

        // eager loop (design-notes §3): launch node by node, synchronize once.
        // S8/S11-lite pipeline: submit every node without waiting and drain
        // once at the end. It is OFF by default: a CS is FIFO only per queue,
        // and an op's partitions span several queues, so a consumer partition
        // can read a producer's output before the producer's partition on
        // another queue has retired whenever the two use different index-space
        // mappings (the K16 quantizer bug, and the e2e word-salad bug: the
        // model is coherent only with per-op waits). Enable with
        // `GGML_GAUDI_PIPELINE=1` for measurement until S11 orders chunks with
        // SOB dependencies.
        ctx->launcher->set_pipeline(ctx->pipeline_);
        // the loop's skip test, in one place (h1353's next-node scan uses it too)
        const auto skipped = [](const ggml_tensor * t) { return ggml::gaudi::gaudi_graph_node_skipped(t); };
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * node = cgraph->nodes[i];

            // h1451 Stage B: an absorbed router-chain upstream node (SUM_ROWS
            // or CLAMP) is skipped exactly like a metadata node: the chain's
            // DIV node launches the fused kernel instead. The plan is the same
            // one the pass fold used, so folded selection and dispatch agree.
            if (skipped(node) || router_plan.absorbed(node)) {
                continue;
            }

            // h1353: the next node this loop will dispatch (nullptr at the
            // end). The fused quantizer + GEMV route asks whether the bias hold
            // would really pair this GEMV with a following ADD; nothing else
            // reads it. h1451: absorbed chain nodes are not dispatched, so the
            // lookahead skips them too.
            {
                const ggml_tensor * next = nullptr;
                for (int j = i + 1; j < cgraph->n_nodes; j++) {
                    if (!skipped(cgraph->nodes[j]) && !router_plan.absorbed(cgraph->nodes[j])) {
                        next = cgraph->nodes[j];
                        break;
                    }
                }
                ctx->dispatch.next_node = next;
            }

            // h1451 Stage B: on a chain's DIV node hand the dispatcher the
            // fused-chain context (SUM_ROWS source + CLAMP node); every other
            // node sees no chain context (isolated DIV keeps its own kernel).
            ctx->dispatch.router_chain_weights = nullptr;
            ctx->dispatch.router_chain_clamp   = nullptr;
            if (const ggml::gaudi::router_chain_entry * rc = router_plan.fused_div(node)) {
                ctx->dispatch.router_chain_weights = rc->weights;
                ctx->dispatch.router_chain_clamp   = rc->clamp;
            }

            // h1452: the op-count cut's tail-merge lookahead. The launcher
            // decides the cut per launch and cannot see how many launches
            // remain in the burst; the graph loop sees the node list and hands
            // it the count from this node through the burst end (bounded to
            // the cut's small-graph window; no allocation, no env read). The
            // knob and cut are constructor-read, so the scan only runs when the
            // launcher asks for it (tail merge on and cut enabled).
            if (ctx->launcher->cut_tail_lookahead_wanted() && cgraph->n_nodes <= (int) ggml::gaudi::kOpCutSmallGraphMax) {
                const ggml::gaudi::burst_lookahead_env tail_env =
                    ggml::gaudi::gaudi_burst_lookahead_env(*ctx->launcher);
                const ggml::gaudi::burst_lookahead tail =
                    ggml::gaudi::gaudi_cut_tail_lookahead(cgraph->nodes, cgraph->n_nodes, i, tail_env);
                ctx->launcher->set_cut_tail_lookahead(tail.launches_left, tail.certain);
            } else {
                ctx->launcher->set_cut_tail_lookahead(0, false);
            }

            if (trace) {
                GGML_LOG_INFO("ggml-gaudi: graph_compute: node %d %s (%s)\n", i, node->name,
                              ggml_op_name(node->op));
            }
            if (!ggml_gaudi_compute_forward(*ctx->launcher, node, ctx->dispatch)) {
                GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                ctx->launcher->set_pipeline(false);
                ctx->launcher->synchronize();
                GGML_GAUDI_PROF_SET(prof_graph, launched, -1, -1);
                return GGML_STATUS_FAILED;
            }
            // h1188: the build just executed a FILL as a host buffer write (the
            // dispatch's memset/set above). Note it against the pass it precedes
            // so a replay re-issues it -- the node loop is the one place that
            // sees the fill's destination, byte length and constant, and noting
            // it AFTER the dispatch folds in any flush the fill's own range-drain
            // triggered (so the recorded ordinal is where the write truly lands).
            if (pass_cache && node->op == GGML_OP_FILL) {
                // h1191: a fill whose destination is a HOST buffer records a host
                // CPU pointer, not a device VA -- that is the -nkvo 1
                // recurrent-state zero-init. Replaying it would copy_h2d() to
                // that pointer as a device address and page-fault the PDMA
                // (WR_PERM), so such a graph is never cached or replayed. A
                // device-buffer fill (device-KV) is recorded and replayed exactly
                // as before. FILL=0 additionally bypasses EVERY fill-bearing
                // graph (the bisect knob; inert when unset).
                graph_has_fill = true;
                const bool host_dst = node->buffer != nullptr &&
                                      ggml_backend_buffer_is_host(node->buffer);
                if (host_dst) {
                    graph_host_fill = true;  // permanent guard: cannot be replayed safely
                } else if (node->data != nullptr && pass_cache_fill_on()) {
                    float    c;
                    uint32_t bits;
                    memcpy(&c, node->op_params, sizeof(c));
                    memcpy(&bits, &c, sizeof(bits));
                    ctx->launcher->pass_cache_note_fill((uint64_t) (uintptr_t) node->data,
                                                        (uint64_t) ggml_nbytes(node), bits,
                                                        (uint8_t) node->type);
                }
            }
            launched++;
        }
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: graph_compute: done\n");
        }

        // D4: a graph must never end with a held up-projection (the last node
        // is not an ffn_up in any llama.cpp graph, but the hold is one node and
        // this is the backstop). No-op with GGML_GAUDI_D4 off.
        if (!gaudi_d4_flush(*ctx->launcher)) {
            GGML_LOG_ERROR("%s: D4 held launch failed\n", __func__);
            ctx->launcher->set_pipeline(false);
            ctx->launcher->synchronize();
            return GGML_STATUS_FAILED;
        }
        // h89: same backstop for the V+K pair.
        if (!gaudi_vk_flush(*ctx->launcher)) {
            GGML_LOG_ERROR("%s: V+K held launch failed\n", __func__);
            ctx->launcher->set_pipeline(false);
            ctx->launcher->synchronize();
            return GGML_STATUS_FAILED;
        }

        // h36 item 1: same backstop for the delta block (the state CPY is the
        // normal trigger; a graph that ends inside the tower ships it whole).
        if (!gaudi_gdn_block_flush(*ctx->launcher)) {
            GGML_LOG_ERROR("%s: GDN block held launch failed\n", __func__);
            ctx->launcher->set_pipeline(false);
            ctx->launcher->synchronize();
            return GGML_STATUS_FAILED;
        }

        ctx->launcher->set_pipeline(false);
        // L10: every node (and every held launch the flushes above emitted) has
        // been built into this pass, so end_graph()'s flush is the pass to keep.
        if (pass_cache) {
            // h1406: the store decision lives in gaudi-pass-fold.h so the host
            // test pins its precedence. A content-dependent MUL_MAT_ID graph
            // (moe_ids) refuses here; the pre-h1406 fill/hold order is intact.
            // h1446: so does a graph whose build read the per-token cast cache.
            const int refusal = ggml::gaudi::gaudi_pass_store_refusal(
                graph_has_fill, pass_cache_fill_on(), graph_host_fill, gaudi_holds_armed(),
                graph_content_dependent, ctx->launcher->pass_cache_read_token_cache());
            if (refusal != 0) {
                // Counted, not stored.
                ctx->launcher->pass_cache_note_refused(refusal);
            } else if (pass_key_fast) {
                // h1369: the scratch stays reusable; the launcher takes
                // ownership of a copy (stores are the rare miss path).
                ctx->launcher->pass_cache_store(pass_key, std::vector<uint64_t>(pass_words));
            } else {
                ctx->launcher->pass_cache_store(pass_key, std::move(pass_words));
            }
        }
        // S20: close the graph without retiring its last pass. The host then
        // builds and runs the next graph's splits (the 27B's CPU-side delta
        // tower included) while the device executes this one; the next flush
        // waits for it before submitting, and any host copy that touches the
        // in-flight pass drains it first (launcher_drain_for_range).
        const bool ok = ctx->launcher->end_graph() == 0;
        GGML_GAUDI_PROF_SET(prof_graph, launched, -1, -1);
        GGML_GAUDI_PROF_PRINT();  // GGML_GAUDI_PERF_LOGGER per-graph table
        return ok ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    // h400/h392: the delta-tower fusion reads the pre-SCALE q/k at the GDN.
    // ggml frees a tensor at its last consumer, so the GDN must own them; this
    // hook attaches them as src[6]/src[7] and pins them for the allocator.
    static void gaudi_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph,
                                     struct ggml_backend_graph_optimize_params * params);

    static const ggml_backend_i iface;
};

const ggml_backend_i ggml_backend_gaudi_context::iface = {
    /* .get_name                = */ ggml_backend_gaudi_context::get_name,
    /* .free                    = */ ggml_backend_gaudi_context::free,
    /* .set_tensor_async        = */ ggml_backend_gaudi_context::set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_gaudi_context::get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,  // fall back to the generic set/get path
    /* .synchronize             = */ ggml_backend_gaudi_context::synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_gaudi_context::graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ ggml_backend_gaudi_context::gaudi_graph_optimize,
};

// h400 (h392 §2): the backend-side liveness contract for the GDN fusion. The
// framework used to attach q_pre/k_pre (reverted, c2f711d46); a backend may do
// the same inside its own graph-optimize pass, which runs after the scheduler's
// copies and before the allocator. Only runs when the block is enabled, so
// every shipped path is byte-identical.
void ggml_backend_gaudi_context::gaudi_graph_optimize(
    ggml_backend_t backend, struct ggml_cgraph * cgraph,
    struct ggml_backend_graph_optimize_params * params) {
    if (!gaudi_gdn_block_enabled()) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * gdn = cgraph->nodes[i];
        if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[0] == nullptr || gdn->src[1] == nullptr) {
            continue;
        }
        // h37's test: the GDN's q/k are SCALE(RMS_NORM(x)).
        struct ggml_tensor * q = gdn->src[0];
        struct ggml_tensor * k = gdn->src[1];
        if (q->op != GGML_OP_SCALE || k->op != GGML_OP_SCALE ||
            q->src[0] == nullptr || k->src[0] == nullptr) {
            continue;
        }
        if (gdn->src[6] != nullptr || gdn->src[7] != nullptr) {
            continue;  // already attached by someone else
        }
        if (!ggml_backend_dev_supports_op(dev, q) || !ggml_backend_dev_supports_op(dev, k)) {
            continue;  // the SCALEs must be ours to read at all
        }
        gdn->src[6] = q->src[0];
        gdn->src[7] = k->src[0];
        params->add_alloc_dep(params->user_data, gdn->src[6], gdn);
        params->add_alloc_dep(params->user_data, gdn->src[7], gdn);
    }
}

// backend device
//
// Self-contained like the registry below: the ggml_backend_device is a member
// wired to this object in the constructor (context = this, reg back-pointer
// passed in by the registry), and the device accessors are static members —
// in-class bodies are complete-class context, so no declaration-order
// gymnastics. The constructor opens the hlthunk fd and reads the hw_ip info,
// so description and memory numbers reflect the device (or the CI stub).
struct ggml_backend_gaudi_device_impl {
    const int           device;
    const int           fd;            // hlthunk fd (-1 when open failed)
    // Design S: this device's one shared launcher (lazily created by the first
    // context or the load hook) and the recursive mutex serializing every
    // access to it. Destroyed explicitly in the destructor below, before the
    // fd/session teardown; never copied (recursive_mutex is non-copyable, and
    // the device object lives in a unique_ptr).
    ggml::gaudi::shared_launcher_slot launch_slot;
    // h700: the per-fd scal operand shim. Created between open_fd() and
    // memory_total so scal_init (which claims the whole DRAM for FullPool) runs
    // before the first hlthunk_device_memory_alloc on this fd. Null unless
    // GGML_GAUDI_SCAL_OPERANDS brought scal up. Non-const so the dtor can
    // scal_destroy it BEFORE the fd closes.
    std::unique_ptr<ggml::gaudi::scal_operands> scal_ops;
    const uint64_t      memory_total;  // usable DRAM
    const std::string   name;
    const std::string   description;
    // D17: the device's repack arena and the one lock guarding it (and the
    // per-tensor repack entries, whose release mutates its counters). Replaces
    // the old file-scope map<int, repack_arena> + mutex.
    ggml::gaudi::gaudi_arena repack;
    // D6: this device's invalidation hub; backend contexts attach their
    // dispatch state and the Gaudi buffer vtables notify writes/frees.
    ggml::gaudi::gaudi_dispatch_hub hub;
    ggml_backend_device dev;  // handed out as a non-const handle, so not const

    // constructor helpers (static: no members touched)
    static int open_fd() { return hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, /*busid*/ nullptr); }

    static uint64_t read_memory_total(int fd) {
        struct hlthunk_hw_ip_info hw_ip;
        if (fd >= 0 && hlthunk_get_hw_ip_info(fd, &hw_ip) == 0) {
            return hw_ip.dram_enabled ? (hw_ip.dram_size - hw_ip.reserved_dram_size) : 0;
        }
        return 0;
    }

    static std::string make_description(int fd) {
        struct hlthunk_hw_ip_info hw_ip;
        if (fd >= 0 && hlthunk_get_hw_ip_info(fd, &hw_ip) == 0 && hw_ip.card_name[0] != '\0') {
            return std::string((const char *) hw_ip.card_name,
                               strnlen((const char *) hw_ip.card_name, GAUDI_HL_INFO_CARD_NAME_MAX_LEN));
        }
        return "Intel Gaudi HPU";
    }

    ggml_backend_gaudi_device_impl(int32_t device, ggml_backend_reg_t reg) :
        device(device),
        fd(open_fd()),
        scal_ops(ggml::gaudi::scal_operands_open(fd)),
        memory_total(read_memory_total(fd)),
        name(GGML_GAUDI_NAME + std::to_string(device)),
        description(make_description(fd)),
        dev(ggml_backend_device{ /* .iface   = */ iface,
                                 /* .reg     = */ reg,
                                 /* .context = */ this }) {
        // h1335 Item 3: weight-plane placement knob, read once here. Exactly
        // "1" is ON; unset, empty and "0" are OFF; anything else is OFF with
        // one warning line.
        const char * place = ggml::gaudi::knob_getenv("GGML_GAUDI_REPACK_PLACE");
        if (place != nullptr && place[0] == '1' && place[1] == '\0') {
            repack.arena.place_weights = true;
        } else if (place != nullptr && place[0] != '\0' && !(place[0] == '0' && place[1] == '\0')) {
            fprintf(stderr, "ggml-gaudi: GGML_GAUDI_REPACK_PLACE='%s' is not 1 or 0 -- repack placement OFF\n",
                    place);
        }
    }

    ~ggml_backend_gaudi_device_impl() {
        // Design S: drop the shared launcher FIRST, while the fd and the
        // session are still alive (~hlthunk_launcher drains every pending pass
        // and releases its SRAM/DRAM allocations; ~mock_launcher is trivial).
        // Erases this fd's load-map entry and the launcher-registry entry,
        // then resets the slot under its mutex. Runs before the #if so all
        // toolchains release the mock launcher too.
        gaudi_device_release_shared_launcher(this);
#if defined(__GNUC__) || defined(__clang__)
        // h1311: destroy this fd's session FIRST — while scal and the fd are
        // both still alive. With GGML_GAUDI_SCAL_OPERANDS on, scal_operands::
        // open() binds through gaudi_session_for_fd() from THIS constructor,
        // so the session cache completes its construction before this device
        // registry does and is therefore destroyed after it at exit. Without
        // this explicit release the session's scal_stream/scal_copy
        // destructors would free scal buffers (and unmap through the fd)
        // after scal_destroy and after hlthunk_close. See the TEARDOWN ORDER
        // note above session_cache() in gaudi-hlthunk-session.cpp.
        if (fd >= 0) {
            ggml::gaudi::gaudi_session_release(fd);
        }
        // h700: scal_destroy the shim BEFORE the fd closes (scal_destroy
        // releases the pool and the FW it started). The session that held the
        // borrowed pointer is already gone.
        scal_ops.reset();
#endif
        if (fd >= 0) {
            hlthunk_close(fd);
        }
    }

    static ggml_backend_gaudi_device_impl * from_dev(ggml_backend_dev_t dev) {
        return (ggml_backend_gaudi_device_impl *) dev->context;
    }

    static const char * get_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }

    static const char * get_description(ggml_backend_dev_t dev) { return from_dev(dev)->description.c_str(); }

    static void get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        ggml_backend_gaudi_device_impl * impl = from_dev(dev);

        // h700: seam-on, report scal's global_hbm pool (it owns the DRAM after
        // scal_init); seam-off, fall through to the old accounting verbatim.
        size_t scal_free = 0;
        size_t scal_total = 0;
        if (impl->scal_ops != nullptr && impl->scal_ops->pool_info(&scal_free, &scal_total)) {
            *free  = scal_free;
            *total = scal_total;
            return;
        }

        // H1: no allocation accounting — report the usable DRAM as both
        // free and total; accounting arrives with the real allocator work.
        *free  = impl->memory_total;
        *total = impl->memory_total;
    }

    static enum ggml_backend_dev_type get_type(ggml_backend_dev_t dev) {
        GGML_UNUSED(dev);

        return GGML_BACKEND_DEVICE_TYPE_GPU;
    }

    static void get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        props->name        = get_name(dev);
        props->description = get_description(dev);
        props->type        = get_type(dev);
        get_memory(dev, &props->memory_free, &props->memory_total);

        props->caps = {
            /* .async                 = */ false,  // H0: all accessors are synchronous by contract
            /* .host_buffer           = */ false,  // enable when pinned staging memory lands
            /* .buffer_from_host_ptr  = */ false,
            /* .events                = */ false,
            /* .mmap_support          = */ false,
            /* .fast_async_host_input = */ false,
        };
    }

    static ggml_backend_t init_backend(ggml_backend_dev_t dev, const char * params) {
        GGML_UNUSED(params);

        if (q8_trace_on()) {
            GGML_LOG_INFO("ggml-gaudi: init_backend: enter\n");
        }
        ggml_backend_t b = ggml_backend_gaudi_init(from_dev(dev)->device);
        if (q8_trace_on()) {
            GGML_LOG_INFO("ggml-gaudi: init_backend: %s\n", b != nullptr ? "ok" : "failed");
        }
        return b;
    }

    // P1a/P1b: host buffers are device-readable once hlthunk_host_memory_map
    // pins them, and the whole attention-block path depends on it — the KV
    // cache a `-nkvo 1` run keeps on the host is what SET_ROWS writes and what
    // the attention tower reads. Measured on the card (Llama-3.2-1B Q8_0,
    // -p 32 -n 16): host bufts on 83.5 / 20.8 t/s, plus P1b 85.0 / 26.5, versus
    // 82.4 / 17.8 with them off. On by default; GGML_GAUDI_HOST_BUFT=0 restores
    // the old placement (it is a global scheduler change, so keep the escape).
    static bool host_buft_on() {
        return ggml::gaudi::backend_knobs::instance().host_buft();
    }

    static bool supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
        if (ggml_backend_gaudi_buffer_type_impl::is_gaudi(buft)) {
            return ggml_backend_gaudi_buffer_type_impl::from_buft(buft)->device == from_dev(dev)->device;
        }

        // P1a: host buffers are device-readable once hlthunk_host_memory_map
        // pins them (the dispatch translates tensor addresses, `data` stays
        // the host pointer). This is what keeps a host-resident KV cache —
        // including the CPU buft that `-nkvo 1` uses — from forcing a
        // whole-cache copy around every attention node. Off by default: it
        // changes placement globally, including for tensors no op should read
        // over PCIe.
        if (host_buft_on() && ggml_backend_buft_is_host(buft)) {
            return true;
        }

        return false;
    }

    static ggml_backend_buffer_type_t get_buffer_type(ggml_backend_dev_t dev) {
        return ggml_backend_gaudi_buffer_type_impl::get(from_dev(dev)->device);
    }

    static ggml_backend_buffer_type_t get_host_buffer_type(ggml_backend_dev_t dev) {
        GGML_UNUSED(dev);

        return ggml_backend_gaudi_host_buffer_type::get();
    }

    static bool supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
        GGML_UNUSED(dev);

        // h1327: one reference to the process knob table; every gate below is a
        // plain member read. (supports_op runs for every node of every token.)
        const ggml::gaudi::backend_knobs & kb = ggml::gaudi::backend_knobs::instance();

        // leaf/input tensors (src-less GGML_OP_NONE) must be accepted: the
        // scheduler and test-backend-ops probe every tensor in the context,
        // not just op nodes; the eager loop never dispatches them
        if (op->op == GGML_OP_NONE) {
            return true;
        }

        // Metadata-only nodes: a view/reshape/transpose/permute computes
        // nothing (the graph loop skips them), so claiming them is free. They
        // matter for placement: the scheduler and test-backend-ops ask about
        // every tensor, and an unclaimed PV node would drag the whole attention
        // graph off this backend.
        if (op->op == GGML_OP_VIEW || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_PERMUTE ||
            op->op == GGML_OP_TRANSPOSE) {
            return true;
        }

        // debug bisect: GGML_GAUDI_CLAIM_OFF=<comma list of op names>
        if (claim_off(ggml_op_name(op->op))) {
            return false;
        }

        // Claimed ops: ADD (contiguous f32, same shape), MUL_MAT in the GEMV
        // form (f32/f16/bf16/Q8_0/Q4_0/MXFP4/Q6_K weights, f32 activation) —
        // decode (one column) or batched prefill (dim1 = tokens, K16) — and
        // the D7 decode-critical elementwise pair MUL + RMS_NORM. The mock
        // launcher CPU-computes all of them under the stub
        // (GGML_GAUDI_STUB_COMPUTE=1); everything else stays on other backends
        // until its kernel lands.
        if (op->op == GGML_OP_MUL_MAT) {
            const struct ggml_tensor * w   = op->src[0];
            const struct ggml_tensor * x   = op->src[1];
            if (w == nullptr || x == nullptr) {
                return false;
            }
            // h1403: native FP8 E4M3 MUL_MAT (ggml_mul_mat_ext with src[2]=weight
            // scale, src[3]=optional input scale), gated by GGML_GAUDI_FP8
            // (default ON since h1411; GGML_GAUDI_FP8=0 opts out). Contract:
            // ggml::gaudi::fp8::mul_mat_refusal (shared with the claim).
            // Placement: an unallocated harness tensor is
            // admitted (the loader's placement probe also leaves w->data null);
            // a placed weight must be device-resident with its rule-A fp8_143
            // plane already installed by set_tensor. Scale tensors may live in
            // a device or host buffer (gaudi_tensor_addr maps host on demand).
            if (w->type == GGML_TYPE_F8_E4M3) {
                if (!kb.fp8() || gaudi_hlthunk_is_stub()) {
                    return false;
                }
                if (ggml::gaudi::fp8::mul_mat_refusal(op) != nullptr) {
                    return false;
                }
                if (w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer)) {
                    return false;
                }
                if (w->data != nullptr) {
                    ggml::gaudi::fp8::plane_view pv;
                    if (!ggml::gaudi::fp8_plane_cached(w, &pv) || pv.n != (uint32_t) w->ne[1] ||
                        pv.k != (uint32_t) w->ne[0]) {
                        return false;
                    }
                }
                return true;
            }
            // h1203: the upstream "scaled mm" / src1-precision semantics
            // (ggml_mul_mat_ext, PR #28898) are NOT honoured by these kernels.
            // A scale_weight / scale_activations operand (op->src[2] / src[3],
            // reached through the src-index-correct accessor) is a post-matmul
            // multiply the device path never applies -- refuse it, as the
            // BLAS/CANN backends do. The src1 precision hint is subtler: only
            // the F16 weight path violates it. That path casts the f32
            // activation down to f16 (ggml_cast_f32_to_f16 + ggml_gemv_f16a,
            // gaudi-ops.cpp), which PREC_BF16/PREC_F32 forbid and which NaNs
            // on the test's 1e6-range src1; the F32 and Q8_0 weight paths keep
            // src1 at/above the hint and pass the identical tests. So refuse
            // the hint ONLY on F16 weights, preserving the F32/Q8_0 coverage.
            // Neither predicate is on a real model path: the 27B/1B graphs set
            // no weight scale (it only comes from an NVFP4/F8_E4M3 weight or a
            // GGUF .scale tensor) and no src1 hint (only MoE / prec_a4
            // metadata does). Use ggml_get_src_scale -- MUL_MAT_ID's src[2] is
            // ids, not a scale -- and read op_params[3] via ggml_prec_get_src,
            // never op_params[0] (the accumulation hint, which real attention
            // matmuls DO set to BF16).
            if (ggml_get_src_scale(op, 0) != nullptr || ggml_get_src_scale(op, 1) != nullptr) {
                return false;
            }
            const enum ggml_prec src1_prec = ggml_prec_get_src(op, 1);
            if ((src1_prec == GGML_PREC_F32 || src1_prec == GGML_PREC_BF16) &&
                w->type == GGML_TYPE_F16) {
                return false;
            }
            // H4 Phase 4 (catalogue D1): bf16 and f16 weights ride the H2
            // kernels — exact upconvert to f32, same MAC/reduce, so only the
            // weight descriptor's element size and the load intrinsic change.
            // Q8_0 (K8a) takes the int8 MAC kernel: rows in the 256 MAC
            // lanes, K in the loop. Q4_0 (N2) shares that kernel's machinery
            // with a packed nibble plane half the size. Rows are padded up to
            // a 256 multiple by the repack and the kernel predicates its tail
            // store, so any N with a 32-aligned K is claimable. The other
            // quantized types stay unclaimed until their kernels land.
            const bool q8        = w->type == GGML_TYPE_Q8_0;
            const bool q4        = w->type == GGML_TYPE_Q4_0;
            const bool mxfp4     = w->type == GGML_TYPE_MXFP4;
            // D1: Q6_K decodes to a raw 6-bit byte plane on the host and rides
            // the same int8 MAC; its sub-scale is per 16 elements, so K must be
            // a whole super-block. Q4_K (h23) is the first AFFINE type —
            // d*sc*q - dmin*m per 32-element sub-block — so it carries a
            // scale+min pair and its own quantizer variant that also emits the
            // activation block sums; K must be a 256 multiple (QK_K). Q5_K
            // (K37) is the same affine split with 5-bit codes in a byte plane;
            // IQ4_XS (K38) is MXFP4's machinery with the kvalues_iq4nl table
            // and a signed f32 scale, also a 256 multiple.
            const bool q6k       = w->type == GGML_TYPE_Q6_K && !kb.q6k_off();
            const bool q4k       = w->type == GGML_TYPE_Q4_K && !kb.q4k_off();
            const bool q5k       = w->type == GGML_TYPE_Q5_K && !kb.q5k_off();
            const bool iqx       = w->type == GGML_TYPE_IQ4_XS && !kb.iq4_xs_off();
            const bool quant     = q8 || q4 || mxfp4 || q6k || q4k || q5k || iqx;
            const bool weight_ok = w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_BF16 ||
                                   w->type == GGML_TYPE_F16 || quant;
            if (op->type != GGML_TYPE_F32 || !weight_ok || x->type != GGML_TYPE_F32) {
                return false;
            }
            // P1a: the quantized repack reads the weight through the device
            // copy path (it uses w->data as a device VA), so a host-resident
            // quantized weight is not claimable even when host bufts are.
            if (quant && w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer)) {
                return false;
            }
            if (quant && ((w->ne[0] % 32) != 0 || w->ne[0] <= 0 || w->ne[1] <= 0)) {
                return false;
            }
            if ((q6k || q4k || q5k || iqx) && (w->ne[0] % 256) != 0) {
                return false;
            }
            // GEMV / batched GEMV: one output row per weight row, dim1 is the
            // batch (token) axis. n = 1 is decode, n > 1 is prefill — the
            // kernels carry it as index-space dim1 (K16), so one launch covers
            // every column. Higher dims (the broadcast/repeat cases) stay
            // unclaimed. The f16/bf16 upconvert kernels have no token axis
            // yet, so those weight types remain decode-only, with one
            // exception: h133's f16 token-tile GEMM.
            //
            // h133: the f16 prefill GEMM puts 128 output rows in the lanes of
            // one f16 weight load and runs K2_N=8 column accumulators over it.
            // It needs an f16 weight (the cast activation is built at dispatch),
            // a 128-aligned N (full lane stores) and an 8-aligned n_tok (full
            // column tiles); the CI stub's mock launcher has no arm for it, so
            // the stub keeps the CPU fallback.
            //
            // OPT-IN: the card A/B at ce59a1e00 measured it SLOWER than the CPU
            // fallback (1B F16 pp512 363.53 vs 389.77 t/s, -6.75 %), so the
            // shipped default stays the CPU path. GGML_GAUDI_F16_GEMM=1 enables
            // it (coverage/MME experiments); the ELF and claim stay loadable.
            const bool f16g_on = kb.f16_gemm();
            const bool f16_gemm = f16g_on && w->type == GGML_TYPE_F16 && x->ne[1] >= 8 &&
                                  (x->ne[1] % 8) == 0 && (w->ne[1] % 128) == 0 &&
                                  !gaudi_hlthunk_is_stub();
            if (x->ne[2] != 1 || x->ne[3] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
                return false;
            }
            if (op->ne[1] != x->ne[1]) {
                return false;
            }
            // h747: with GGML_GAUDI_WEIGHT_ON_DEVICE, admit a BF16 MUL_MAT weight
            // in llama.cpp's *placement probe* so select_weight_buft
            // (llama-model-loader.cpp:1080) picks the Gaudi DEVICE buffer. The
            // probe (weight_buft_supported, :1071) hands us a dummy candidate
            // buffer (w->buffer != null, not host) and a weight whose w->data is
            // still null; a real runtime node has a placed weight (w->data !=
            // null). So this only fires for the 512-token placement probe -- the
            // batched (>1-token) BF16 prefill node stays a CPU node as shipped.
            // Decode (x->ne[1] == 1) is already claimed below this line.
            const bool bf16_placement_probe =
                weight_on_device_enabled() && w->type == GGML_TYPE_BF16 && x->ne[1] > 1 &&
                w->buffer != nullptr && w->data == nullptr &&
                !ggml_backend_buffer_is_host(w->buffer);
            // h774/h783/h1357: admit a PLACED bf16 weight (w->data != nullptr --
            // the opposite of the 0-byte placement probe above) for a
            // multi-token MUL_MAT. The claim is DEFAULT ON now, so this is the
            // shipped prefill admission: the same MME_MUL_MAT gate as the claim
            // (unset/empty = ON, "0" = the opt-out), the bf16 side of the dt
            // selector (auto or bf16), the device residency the claim's
            // w->data-as-VA assumes, and !gaudi_hlthunk_is_stub() (the
            // supports_op analogue of the claim's l.real_device()). It does NOT
            // widen onto the TPC path (f16_gemm needs GGML_TYPE_F16).
            // h1334 A4: the weight must be where the MME can read it. A PLACED weight has to be on a device
            // buffer (a host-resident weight would hand the descriptor a host address). test-backend-ops asks
            // supports_op BEFORE it allocates (tests/test-backend-ops.cpp:1489-1500), so a harness tensor has
            // no buffer yet and is allocated on the backend under test right after; a not-yet-allocated weight
            // is therefore admitted, a placed one is checked. Both MME terms below use it. A runtime node
            // always has a buffer, so the rule adds nothing outside the harness.
            const bool mme_weight_ok =
                w->buffer == nullptr || (w->data != nullptr && !ggml_backend_buffer_is_host(w->buffer));
            const ggml::gaudi::mme_dt_t mme_dt      = mme_dt_selector();
            const bool                  mme_dt_auto = mme_dt == ggml::gaudi::mme_dt_t::auto_;
            // h1363: the MME plan carries exactly ONE activation, and the
            // vendored generator splits some multi-token shapes into several
            // (GaudiMmeDesc.ActivationSplitLadder). Ask the exact memoized
            // predicate about the shape the claim plans -- {m = tokens,
            // n = weight rows, k = contraction} (gaudi-ops.cpp's plan shape) --
            // with the seam dtype the claim resolves by the same shared
            // mme_seam_is_bf16 rule from its own MME_DT read. Only asked for
            // f16/bf16 weights with more than one token while the claim is on,
            // so every other op keeps today's verdict with no predicate call.
            const ggml::gaudi::mme::desc_dtype mme_dtype =
                ggml::gaudi::mme_seam_is_bf16(mme_dt, w->type)
                    ? ggml::gaudi::mme::desc_dtype::bf16
                    : ggml::gaudi::mme::desc_dtype::fp16;
            const bool mme_one_activation =
                !((w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) && x->ne[1] > 1 &&
                  kb.mme_mul_mat()) ||
                ggml::gaudi::mme::fits_one_activation(
                    { (uint32_t) x->ne[1], (uint32_t) w->ne[1], (uint32_t) w->ne[0] }, mme_dtype);
            const bool bf16_mme_prefill =
                w->type == GGML_TYPE_BF16 && x->ne[1] > 1 &&
                mme_weight_ok && kb.mme_mul_mat() && mme_one_activation &&
                (mme_dt_auto || mme_dt == ggml::gaudi::mme_dt_t::bf16) && !gaudi_hlthunk_is_stub();
            // h1334 A1: admit an f16 multi-token MUL_MAT to the same MME claim
            // when the descriptor emitter emits it as a SINGLE activation (the
            // port carries exactly one; gaudi-mme-desc.cpp:186 rejects a split
            // shape, and a claimed node whose claim refuses at dispatch fails
            // the op). The h1334 census (test-gaudi-mme-desc,
            // GaudiMmeDesc.CensusF16GemmShapes) pins the shape class as fully
            // accepted: n_tok <= 8 with a 256-aligned K. Narrow on purpose --
            // every other f16 GEMM shape stays unclaimed. Same guards as
            // bf16_mme_prefill, with the f16 side of the dt selector (auto or
            // an explicit fp16; an explicit bf16 pins the seam away from F16).
            // h1334 A3: the weight must be where the MME can read it (the
            // shared predicate above).
            const bool f16_mme_prefill =
                w->type == GGML_TYPE_F16 && x->ne[1] > 1 &&
                x->ne[1] <= 8 && (w->ne[0] % 256) == 0 &&
                mme_weight_ok && kb.mme_mul_mat() && mme_one_activation &&
                (mme_dt_auto || mme_dt == ggml::gaudi::mme_dt_t::fp16) && !gaudi_hlthunk_is_stub();
            if (x->ne[1] > 1 && !(quant || w->type == GGML_TYPE_F32 || f16_gemm || bf16_placement_probe ||
                                  bf16_mme_prefill || f16_mme_prefill)) {
                return false;
            }
            if (w->ne[0] != x->ne[0] || op->ne[0] != w->ne[1]) {
                return false;
            }
            return ggml_is_contiguous(op) && ggml_is_contiguous(w) && ggml_is_contiguous(x);
        }

        // h1406: MoE ops (GGML_OP_MUL_MAT_ID / GGML_OP_ADD_ID), gated by the
        // GGML_GAUDI_MUL_MAT_ID knob (default ON since h1411; =0 opts out).
        // The form predicate and its contract live in gaudi-moe-id.h (pinned
        // card-free by tests/test-gaudi-moe-id.cpp); this site adds only the
        // backend state the header cannot see: the FP8 knob, the stub, and a
        // placed F8 weight's buffer/plane readiness. Refusals return false
        // (NOT_SUPPORTED), never assert.
        if (op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_ADD_ID) {
            if (!kb.mul_mat_id()) {
                return false;
            }
            if (op->op == GGML_OP_ADD_ID) {
                if (ggml::gaudi::moe::add_id_refusal(op) != nullptr) {
                    return false;
                }
                // h1407: the ADD_ID dispatch runs the flat additive kernel; the
                // tail body is required when the element count is not a 64
                // multiple (same gate as the dense ADD claim).
                if (ggml_nelements(op) % 64 != 0 && !gaudi_add_tail_enabled()) {
                    return false;
                }
                return true;
            }
            ggml::gaudi::moe::admit_env env;
            env.fp8_enabled = kb.fp8();
            env.fp8_stub    = gaudi_hlthunk_is_stub();
            const struct ggml_tensor * w = op->src[0];
            if (w != nullptr && ggml::gaudi::moe::quant_weight_type(w->type)) {
                // h1408: the quantized expert repack reads the weight through
                // the device copy path, so a placed host-resident quantized
                // weight is refused (same P1a rule as dense MUL_MAT).
                env.quant_weight_host = w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer);
            }
            if (w != nullptr && w->type == GGML_TYPE_F8_E4M3) {
                env.fp8_weight_host = w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer);
                if (w->data != nullptr) {
                    ggml::gaudi::fp8::plane_view pv;
                    if (ggml::gaudi::fp8_plane_cached(w, &pv) && pv.n == (uint32_t) w->ne[1] &&
                        pv.k == (uint32_t) w->ne[0] && pv.n_as == (uint32_t) w->ne[2]) {
                        env.fp8_plane_ready = true;
                    } else if (w->view_src != nullptr && ggml::gaudi::fp8::moe_weight_geometry_ok(w)) {
                        // h1407: an m_v view's plane is built lazily at
                        // dispatch from the device bytes; set_tensor never saw
                        // its strided layout.
                        env.fp8_plane_ready = true;
                    } else {
                        env.fp8_plane_ready = false;
                    }
                }
            }
            return ggml::gaudi::moe::mul_mat_id_refusal(op, env) == nullptr;
        }

        // D7: elementwise multiply. Claimed for f32, contiguous, and either
        // the same shape on both sides (SWIGLU) or a rank-1 {ne0} weight that
        // broadcasts over rows (the model-norm weight). Other broadcast forms
        // (ne1/ne2/ne3) stay on the CPU.
        if (op->op == GGML_OP_MUL) {
            const struct ggml_tensor * a = op->src[0];
            const struct ggml_tensor * b = op->src[1];
            if (a == nullptr || b == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
                return false;
            }
            if (ggml_nelements(op) != ggml_nelements(a)) {
                return false;
            }
            const bool same = b->ne[0] == a->ne[0] && b->ne[1] == a->ne[1] && b->ne[2] == a->ne[2] &&
                              b->ne[3] == a->ne[3];
            const bool bcast = b->ne[0] == a->ne[0] && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1;
            if (!same && !bcast) {
                // h1441: the shared-expert / PLE gate's scalar-broadcast MUL
                // (b is {1,1,1,1}, a is the flattened {2048,1} or {2048,hc,1}
                // activation). GGML_GAUDI_CLAIM_MUL_SCALAR, default ON, `=0`
                // off; the form predicate is gaudi-h1441-claims.h.
                // Dispatch chooses the scalar body by shape (gaudi-ops.cpp).
                if (kb.claim_mul_scalar() && !gaudi_hlthunk_is_stub() &&
                    ggml::gaudi::mul_scalar_claim_refusal(op) == nullptr) {
                    if (kb.claim_trace()) {
                        GGML_LOG_INFO("ggml-gaudi: MUL scalar-bcast CLAIMED (%s)\n", op->name);
                    }
                    return true;
                }
                // h1443: the MoE weighted combine's dim0-broadcast MUL
                // (a {2048,8,1}, b {1,8,1}, decode only). GGML_GAUDI_CLAIM_MUL_DIM0,
                // default ON, `=0` off; the form predicate is
                // gaudi-h1443-claims.h. Dispatch chooses the dim0 body by
                // shape (gaudi-ops.cpp).
                if (kb.claim_mul_dim0() && !gaudi_hlthunk_is_stub() &&
                    ggml::gaudi::mul_dim0_claim_refusal(op) == nullptr) {
                    if (kb.claim_trace()) {
                        GGML_LOG_INFO("ggml-gaudi: MUL dim0-bcast CLAIMED (%s)\n", op->name);
                    }
                    return true;
                }
                return false;
            }
            return ggml_is_contiguous(op) && ggml_is_contiguous(a) && ggml_is_contiguous(b);
        }

        // D7: fused SwiGLU (ggml_swiglu_split: a = gate, b = up). Only the
        // two-source, non-swapped form is claimed; the stacked (src1 == null)
        // and swapped variants stay on the CPU.
        if (op->op == GGML_OP_GLU) {
            const struct ggml_tensor * a = op->src[0];
            const struct ggml_tensor * b = op->src[1];
            // only ggml_swiglu_split: two sources, not swapped, f32
            if (a == nullptr || b == nullptr || ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
                return false;
            }
            int32_t swapped = 0;
            memcpy(&swapped, op->op_params + 4, sizeof(swapped));
            if (swapped != 0) {
                return false;
            }
            if (a->ne[0] != op->ne[0] || b->ne[0] != op->ne[0] || a->ne[1] != op->ne[1] ||
                b->ne[1] != op->ne[1] || a->ne[2] != op->ne[2] || b->ne[2] != op->ne[2] ||
                a->ne[3] != op->ne[3] || b->ne[3] != op->ne[3]) {
                return false;
            }
            return ggml_is_contiguous(op) && ggml_is_contiguous(a) && ggml_is_contiguous(b);
        }

        // D7: RMS norm, f32, same shape in/out. The eps scalar is
        // uploaded by the dispatch (op_params -> a cached device word).
        if (op->op == GGML_OP_RMS_NORM) {
            const struct ggml_tensor * a = op->src[0];
            if (a == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
                return false;
            }
            if (op->ne[0] != a->ne[0] || op->ne[1] != a->ne[1] || op->ne[2] != a->ne[2] ||
                op->ne[3] != a->ne[3]) {
                return false;
            }
            // h192: contiguous inputs keep the shipped one-axis body. A strided
            // input is claimable only under the strict knob, and only in the
            // form the tensor unit can walk: dim0 unit (hard limit, h54), dims
            // 1-2 the only strided axes (the body carries those two) and both
            // strides a whole number of f32 elements (the descriptor carries
            // ELEMENT strides). Dense output is already required by the shape
            // equality above plus ggml_is_contiguous(op).
            return ggml_is_contiguous(op) &&
                   (ggml_is_contiguous(a) ||
                    (rms_strided_enabled() && a->nb[0] == ggml_element_size(a) && a->ne[3] == 1 &&
                     a->nb[1] % 4 == 0 && a->nb[2] % 4 == 0));
        }

        // qwen3.5 hybrid ladder (delta-net tower): SCALE is a per-layer f32
        // multiply of q and of the recurrent state. Unclaimed it is a one-op
        // host split between two device segments — on a 27B decode token the
        // `CPY+GET_ROWS+SCALE` split costs 246 us x 48 layers.
        //
        // Opt-in for the token-scaling instances (GGML_GAUDI_CLAIM_EXTRA=1)
        // because they MEASURED NEGATIVE as a performance claim: same build,
        // qwen35-27B Q4_0, -p 8 -n 8 -nkvo 1, claims on 19.00 pp8 / 5.10 tg8
        // vs claims off 23.19 / 5.61. The splits do merge, but each claimed op
        // adds device-side launch and sync work to a stream that is only ~60 %
        // busy, and the CPU version was running while the device was idle.
        // h21 tried a per-op gate here (single-row / <= 4096 elements) so the
        // 3 MB state planes could be claimed in both phases: tg8 5.93, i.e.
        // worse than off (6.14) and than the whole set behind this switch
        // (4.49 on the same build) -- the rule bought the state plane and paid
        // for it in launches. Back to the h19 switch; the set A/B lives in
        // GGML_GAUDI_CLAIM_DELTA below.
        // SCALE is also a prerequisite for the `-nkvo 0` route, where the
        // recurrent cache is device-resident and an unclaimed op aborts.
        //
        // h279: that prerequisite was documented but never implemented -- the
        // env gate below still refused the graph's state-zeroing SCALE, so the
        // 27B CLI aborted at graph reserve on `cache_r_l0 (reshaped) (view)
        // (view)` (pre-allocated in GAUDI0, ggml-backend.cpp:1349). Claim on
        // RESIDENCY alone, the same rule h42 gave CPY: a root that is already
        // in a non-host buffer cannot be moved, so refusing it is a hang. The
        // env gate still governs graph-allocated token-scaling instances, which
        // remain the measured-negative set and stay on the CPU.
        if (op->op == GGML_OP_SCALE) {
            // h1441: the hyper-connection combine's post weight
            // `w = ggml_scale(ggml_sigmoid(inject), 2.0f)` at decode is the
            // tiny {4,1} f32 tensor (qwen4exp.cpp:460-461). The existing
            // exact body (kernels/scale_f32_gaudi2.c, one f32 multiply) is
            // claimed ONLY for that form, behind GGML_GAUDI_HC_POST (default
            // ON, `=0` off). Every other SCALE — including the 284
            // CPU SCALE islands (h1429 measured a bare claim at -2.60 %) —
            // falls through to the existing gates below unchanged.
            if (kb.hc_post() && !gaudi_hlthunk_is_stub() &&
                ggml::gaudi::hc_post_scale_claim_refusal(op) == nullptr) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: HC POST SCALE CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            // h1443: the standalone decode SCALE islands (the 80 hyper-connection
            // mixes + the head result_norm at {2048,1}, and the 10 indexer
            // pooled-key means at {128,1}; 1/hc = 1/kpool = 0.25). Claimed
            // ONLY behind GGML_GAUDI_CLAIM_SCALE_DECODE (default ON, `=0` off)
            // and ONLY for those forms through gaudi-scale-decode-gate.h;
            // the broad scale claim family and the h1441 {4,1} form are
            // untouched, and prefill / biased / non-f32 / strided SCALE nodes
            // fall through to the existing gates unchanged.
            if (kb.claim_scale_decode() && !gaudi_hlthunk_is_stub() &&
                ggml::gaudi::scale_decode_claim_refusal(op) == nullptr) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: SCALE exact CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            // h1201: the scalar l2-norm fold claim (default OFF,
            // GGML_GAUDI_RMS_NORM_SCALE_S). Claim a SCALE ONLY when its producer
            // is an RMS_NORM whose own input is contiguous — exactly the shape
            // the dispatch's hold + rms_scale_pairs fold fires on — so the claim
            // adds NO launch (unlike the broad CLAIM_EXTRA set). The predicates
            // mirror gaudi-ops.cpp (rms_scale_pairs + the :3320 hold gate), so a
            // claimed SCALE always folds; a non-foldable one (strided prefill,
            // bias != 0, non-f32, wrong shape, stub) is NOT claimed and stays the
            // CPU island it is today. This must come before the env/residency gate
            // below, which returns false for an unclaimed graph-allocated SCALE.
            if (rms_norm_scale_fold_on() && rms_norm_scale_hold_on() && op->src[0] != nullptr &&
                op->src[0]->op == GGML_OP_RMS_NORM && op->src[0]->src[0] != nullptr &&
                !gaudi_hlthunk_is_stub()) {
                const struct ggml_tensor * n = op->src[0];
                const struct ggml_tensor * x = n->src[0];
                float                       bias = 0.0f;
                memcpy(&bias, op->op_params + 1, sizeof(bias));
                const bool shapes = op->ne[0] == n->ne[0] && op->ne[1] == n->ne[1] &&
                                    op->ne[2] == n->ne[2] && op->ne[3] == n->ne[3];
                if (bias == 0.0f && op->type == GGML_TYPE_F32 && n->type == GGML_TYPE_F32 &&
                    x->type == GGML_TYPE_F32 && shapes && ggml_is_contiguous(op) &&
                    ggml_is_contiguous(n) && ggml_is_contiguous(x)) {
                    return true;
                }
            }
            const bool resident = [&]() {
                const struct ggml_tensor * r = op;
                while (r->view_src != nullptr) { r = r->view_src; }
                return r->buffer != nullptr && !ggml_backend_buffer_is_host(r->buffer);
            }();
            // h1014: the GDN l2-norm SCALE `scale(rms_norm(x), 1/sqrt(n))`
            // (models.h:14-18, qwen35.cpp:441-442) is a full-tensor scalar
            // multiply the device body already evaluates (op_params[0] -> s,
            // gaudi-ops.cpp:3298), so its 96 instances (48 q + 48 k) clear
            // every check below; only this env/residency gate keeps them on
            // the CPU. There the device RMS_NORM output crosses d2h to reach
            // the SCALE -- h966's 96 x 8 KiB bucket. This knob admits exactly
            // those graph-allocated node claims so a card run can read the
            // copy census: if the bucket falls by ~96 the copy is removed; if
            // only the op field flips (RMS_NORM-out -> SCALE-out) it is
            // relabelled, and the consumer (GATED_DELTA_NET, still CPU under
            // -nkvo 1) keeps the crossing. Empty = OFF; the on-form check reads "0" as ON, so
            // the OFF arm must be an empty assignment (the compose forward).
            // h1190 bisect: GGML_GAUDI_CLAIM_SCALE=0 suppresses only the EXTRA
            // contribution (graph token scaling); the residency rule still
            // claims device-resident state planes exactly as at the D cell.
            const bool extra_scale = kb.claim_extra() && !kb.claim_scale_off();
            const bool scale_on_knob = kb.claim_scale_on();
            if (!extra_scale && !gaudi_gdn_block_enabled() &&
                !scale_on_knob && !resident) {
                return false;
            }
            const struct ggml_tensor * a = op->src[0];
            if (a == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
                return false;
            }
            // op_params is {scale, bias} as two floats, but op_params itself is
            // an int32 array — index by element, not by byte (op_params + 4 is
            // 16 bytes in, which silently read zero and claimed the biased
            // form). The kernel is a plain multiply, so a non-zero bias
            // (ggml_scale_bias) stays on the CPU; nothing in the delta-net
            // tower uses one, and the test suite caught this one.
            float bias = 0.0f;
            memcpy(&bias, op->op_params + 1, sizeof(bias));
            if (bias != 0.0f) {
                return false;
            }
            if (op->ne[0] != a->ne[0] || op->ne[1] != a->ne[1] || op->ne[2] != a->ne[2] ||
                op->ne[3] != a->ne[3]) {
                return false;
            }
            return ggml_is_contiguous(op) && ggml_is_contiguous(a);
        }

        // qwen3.5 hybrid ladder: the three unary ops the delta-net tower runs
        // per SSM layer (SILU on the conv output, SIGMOID on the beta gate,
        // SOFTPLUS on the dt gate). One ELF per op; the rest of GGML_OP_UNARY
        // (gelu, relu, exp, ...) stays on the CPU until something needs it.
        // Opt-in for the same measured reason as SCALE above (h19's switch).
        if (op->op == GGML_OP_UNARY) {
            // h1485: the device SiLU on the delta-net conv output
            // (GGML_GAUDI_CONV_SILU, strict opt-in, default OFF). Narrow
            // structural predicate (gaudi-conv-update-claims.h
            // conv_update_silu_form): f32 SILU over the claimed-or-unclaimed
            // decode conv-update SSM_CONV output row {10240, 1, 1, 1} — never
            // a blanket SILU (prefill, other widths, leaf/non-conv and
            // host-state forms are refused). With GGML_GAUDI_CONV_UPDATE on,
            // both the conv output and this SILU live on the device, so the
            // 40,960-B conv-output d2h read-back disappears and the SILU
            // rides the pass as a dependent chunk (no scratch, no hold: the
            // body is a pointwise elementwise pass, range-tracked through its
            // in/out tensor addresses like any TPC op; the L10 pass key
            // already carries the node's op/VAs/shapes). The body is
            // kernels/silu_exact_f32_gaudi2.c via the UNARY SILU dispatch.
            if ((kb.conv_silu() || kb.conv_fused()) && !gaudi_hlthunk_is_stub() &&
                ggml::gaudi::conv_update_silu_form(op)) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: conv-update SILU CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            // h1440 Item 2: the exact SIGMOID claim. STRICT opt-in
            // GGML_GAUDI_SIGMOID_EXACT, default OFF, kept SEPARATE from the
            // broad claim family below: SILU and SOFTPLUS stay unclaimed by
            // this knob, and claim_all / sp_fusable / the per-op off knobs are
            // untouched. The pure shape gate (gaudi-sigmoid-exact-gate.h)
            // admits exactly the decode forms of the 141 standalone islands
            // (hc_gate 8192, beta gate {1,32}, z gate {128,32}) and refuses
            // prefill, non-f32, non-contiguous and anything else. No hold and
            // no shared state: the body is a pointwise elementwise pass, so a
            // claimed node rides the producer's pass as dependent chunks.
            if (kb.sigmoid_exact() && !gaudi_hlthunk_is_stub() &&
                ggml::gaudi::sigmoid_exact_claim_refusal(op) == nullptr) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: SIGMOID exact CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            // h971: the softplus x scale fusion needs the softplus CLAIMED so
            // the launcher sees the node at all (it is a one-op host island
            // today). GGML_GAUDI_GEMV_SP claims SOFTPLUS alone; SILU and
            // SIGMOID stay on the CPU -- their own claim is the h19
            // measured-negative set, and neither sits between two device
            // segments the way this one does.
            // h1240: DEFAULT ON, parsed exactly like the fusion's arming half
            // (gemv_sp_on() in gaudi-ops.cpp): unset / empty (what compose
            // forwards for an unset knob) and any value but the literal "0"
            // keep it ON. h1216 flipped that half and left this one in the
            // opt-in form, so on the flagless default SOFTPLUS was never
            // claimed and the measured fusion only ran with the knob set by
            // hand. The claim is scoped by sp_fusable() below.
            const bool sp_fuse = kb.gemv_sp();
            const bool claim_all = kb.claim_extra() || gaudi_gdn_block_enabled();
            if (!claim_all && !sp_fuse) {
                return false;
            }
            const struct ggml_tensor * a = op->src[0];
            if (a == nullptr) {
                return false;
            }
            const enum ggml_unary_op uop = ggml_get_unary_op(op);
            if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID &&
                uop != GGML_UNARY_OP_SOFTPLUS) {
                return false;
            }
            if (!claim_all && uop != GGML_UNARY_OP_SOFTPLUS) {
                return false;
            }
            // h1240: claim SOFTPLUS by default ONLY where the fusion can take it
            // (one chain, one column). Everywhere else the node stays a host
            // island, as it was before this default existed.
            if (!claim_all && !sp_fusable(op)) {
                return false;
            }
            // h1190 bisect: per-op OFF knobs (default ON; unset leaves the cell
            // byte-identical). The off-form check is exactly "0", so an empty/absent
            // value keeps every op claimed.
            if (uop == GGML_UNARY_OP_SILU     && kb.claim_silu_off())     return false;
            if (uop == GGML_UNARY_OP_SIGMOID  && kb.claim_sigmoid_off())  return false;
            if (uop == GGML_UNARY_OP_SOFTPLUS && kb.claim_softplus_off()) return false;
            if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
                return false;
            }
            if (op->ne[0] != a->ne[0] || op->ne[1] != a->ne[1] || op->ne[2] != a->ne[2] ||
                op->ne[3] != a->ne[3]) {
                return false;
            }
            return ggml_is_contiguous(op) && ggml_is_contiguous(a);
        }

        // P1b: ROPE, GGML_ROPE_TYPE_NORMAL only. The kernel rotates adjacent
        // pairs over a 3-D {n_rot, n_head, n_tok} view, so the claim is
        // deliberately narrow: f32, n_dims == ne0 (nothing outside the rotated
        // window to copy through), no offset window, contiguous, and
        // ext_factor == 0 (YaRN's ramp is not on the device; ggml's default
        // for this model has it off). Both the with- and without-factors forms
        // are claimed — the dispatcher folds the factors into inv_freq.
        if (op->op == GGML_OP_ROPE) {
            // P1b pays off only together with the cache write: claiming rope
            // without SET_ROWS adds two launches per layer and removes no
            // boundary (measured -23% decode). Both are gated on the host-buft
            // knob so the pair always lands together.
            if (!host_buft_on()) {
                return false;
            }
            const struct ggml_tensor * a    = op->src[0];
            const struct ggml_tensor * pos  = op->src[1];
            const struct ggml_tensor * freq = op->src[2];
            if (a == nullptr || pos == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32) {
                return false;
            }
            if (freq != nullptr && freq->type != GGML_TYPE_F32) {
                return false;
            }

            // op_params is int32_t[16]: n_dims, mode, ..., ext_factor, ...,
            // n_offs (ggml_rope_impl's packing)
            const int32_t n_dims = op->op_params[1];
            const int32_t mode   = op->op_params[2];
            const int32_t n_offs = op->op_params[15];
            float         ext_factor;
            memcpy(&ext_factor, op->op_params + 7, sizeof(ext_factor));

            if (kb.claim_trace()) {
                GGML_LOG_INFO("ggml-gaudi: rope probe: n_dims %d mode %d n_offs %d ext %g type %d ne0 %lld ne2 %lld po0 %lld cont %d/%d\n",
                              n_dims, mode, n_offs, ext_factor, (int) op->type, (long long) a->ne[0],
                              (long long) a->ne[2], (long long) pos->ne[0],
                              (int) ggml_is_contiguous(a), (int) ggml_is_contiguous(op));
            }
            if (mode != GGML_ROPE_TYPE_NORMAL || ext_factor != 0.0f || n_offs != 0) {
                return false;
            }
            if (n_dims != a->ne[0] || n_dims <= 0 || (n_dims % 64) != 0) {
                return false;
            }
            if (pos->ne[0] != a->ne[2] || a->ne[3] != 1) {
                return false;
            }
            if (freq != nullptr && freq->ne[0] < n_dims / 2) {
                return false;
            }
            if (op->ne[0] != a->ne[0] || op->ne[1] != a->ne[1] || op->ne[2] != a->ne[2]) {
                return false;
            }
            return ggml_is_contiguous(a) && ggml_is_contiguous(op);
        }

        // P1c / D8: fused attention. Claimed for the shapes llama's graphs
        // produce: f16 K/V, f32 q, a mask, no sinks, no ALiBi, no softcap,
        // head_dim 64 / 128 / 256, any token count. The token axis is the
        // *only* axis of q's 1/2 pair that is not the head axis, and the two
        // layouts in the tree present them in opposite order — llama.cpp and
        // test-backend-ops both build q as {DK, n_tok, n_head}, while the
        // twin some harnesses hand over is {DK, n_head, n_tok}. The mask
        // disambiguates when it carries more than one row (llama's prefill
        // mask is {n_kv, n_tok}); a single-row mask leaves the layout to the
        // remaining clues, see below. The dispatcher normalizes q and out to
        // {D, n_tok, n_head} and k/v to {DK, n_head_kv, n_kv}, so the kernel
        // sees one layout and the descriptors keep the element strides.
        if (op->op == GGML_OP_FLASH_ATTN_EXT) {
            auto rej = [&](int line) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: fattn reject at line %d\n", line);
                }
                return false;
            };
            if (!host_buft_on()) {
                // the K/V cache is host memory under -nkvo 1: without host
                // bufts this is a whole-cache copy, not a win
                return rej(__LINE__);
            }
            // Default ON since the sound carrier landed (2026-10-29): batch
            // mode is one CS per pass and the wait/publish chunks order it,
            // so the fused path is one well-ordered launch per layer instead
            // of a CPU tower. Card (Llama-3.2-1B Q8_0, -p 32 -n 16, device
            // cache): pp32 222.5 -> 208.6 (-6 %), tg16 29.6 -> 35.4 (+20 %,
            // 1.01x the same host's CPU) — decode was the metric this backend
            // trailed on, so the pair wins as a default. The old opt-in note
            // (tg16 26.46 -> 23.27 under per-op waits) was the per-op path,
            // not the fused kernel. GGML_GAUDI_ATTN=0 opts out.
            if (kb.attn_off()) {
                return rej(__LINE__);
            }
            const struct ggml_tensor * q = op->src[0];
            const struct ggml_tensor * k = op->src[1];
            const struct ggml_tensor * v = op->src[2];
            const struct ggml_tensor * m = op->src[3];
            // src[5] is the K/V row list of ggml_flash_attn_ext_rows. The dense
            // body walks every cache row and never reads the list, and the
            // shape checks below compare the mask against the cache row count,
            // so a list whose length happens to equal n_kv would be claimed
            // here and answered with the wrong rows. Refuse it by name.
            if (q == nullptr || k == nullptr || v == nullptr || m == nullptr ||
                op->src[4] != nullptr || op->src[5] != nullptr) {
                return rej(__LINE__);
            }
            if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
                k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || m->type != GGML_TYPE_F16) {
                return rej(__LINE__);
            }
            // one stream; the token axis is one of q's dims 1/2 and the head
            // axis the other. D8: n_tok may be any value (prefill), so the
            // degenerate-dimension trick no longer identifies it — the mask's
            // row count does when it is > 1, and llama's own layout
            // ({DK, n_tok, n_head}, which test-backend-ops shares) otherwise.
            if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) {
                return rej(__LINE__);
            }
            const int64_t n_kv = m->ne[0];
            bool          tok_dim1;
            if (m->ne[1] > 1) {
                if (q->ne[1] == m->ne[1]) {
                    tok_dim1 = true;
                } else if (q->ne[2] == m->ne[1]) {
                    tok_dim1 = false;
                } else {
                    return rej(__LINE__);
                }
            } else if (q->ne[1] == 1) {
                tok_dim1 = true;
            } else if (q->ne[2] == 1) {
                tok_dim1 = false;
            } else {
                tok_dim1 = true;  // single-row mask: assume llama's layout
            }
            const int64_t n_head = tok_dim1 ? q->ne[2] : q->ne[1];
            const int64_t n_tok  = tok_dim1 ? q->ne[1] : q->ne[2];
            if (n_head <= 1 || n_kv <= 0 || n_tok <= 0) {
                return rej(__LINE__);
            }
            // the mask carries one row per q token (llama builds
            // {n_kv, n_tokens}); a single-row mask with a token batch would
            // need a stride-0 token axis, which the card does not honour
            // (GAUDI_FA_MROWS=1 run, 2026-10-31: NMSE 3.4e-2) — do not claim it
            if (m->ne[1] != n_tok) {
                return rej(__LINE__);
            }
            // D8: the token axis is correct on the card at every width
            // (fattn_kv: NMSE 2e-12 at nt 8/16/32, 5.5e-7 at dk 256/kv 16384)
            // but it is SLOWER than the CPU tower it replaces, because one
            // work item per (head, token) leaves the online-softmax chain
            // fully serial per TPC. Measured against the same build with the
            // claim off (1B Q8_0 -nkvo 0, 2026-10-31):
            //   pp32   310.0 vs 328.6 (-5.7 %)   pp128 351.7 vs 403.7 (-12.9 %)
            //   pp512  297.3 vs 386.5 (-23 %)    3B pp32 172.5 vs 165.5 (+4.2 %)
            //   3B pp512 178.1 vs 199.0 (-10.5 %)   27B pp8 (D256) 18.0 vs 24.1
            // so prefill stays on the CPU unless asked for. What pays here is
            // a body that runs several independent chains per work item (the
            // FA tiling item): this shape cannot be fixed by masking tricks,
            // the plain body is ~2.6x the CPU at pp512 even on real work.
            if (n_tok > 1 && !kb.attn_prefill()) {
                return rej(__LINE__);
            }
            // the kernel walks a head row in 64-lane chunks: 64, 128 or 256
            // (Llama-3.2-1B 64, Llama-3.x-3B 128, qwen35's key_length 256).
            // DK must match on q/k/v: the kernel keeps one accumulator width.
            //
            // 256 is correct and (h1204) default-ON behind a device-residency
            // gate, on measured economics, not suspicion: the wide body used to
            // miss by 2-6 % NMSE in the first head of each launch after any
            // large op sweep (it spilled a q chunk to VLM, and the spill store
            // is scheduled against an in-flight `ld_tnsr` — see FA_BODY_NV4);
            // it no longer spills and the unfiltered suite is 646/646 with the
            // 256 claim on. The only model that needs it is qwen35-27B, which
            // at `-nkvo 1` reads the host KV cache over PCIe and loses decode —
            // pp8/tg8 25.16/5.57 with 256 on vs 24.38/6.13 off (2026-10-31,
            // r=3). h1204 flipped the default and gated it on a device-resident
            // K/V (the remedy this note prescribed): at `-nkvo 0` the 256 arm is
            // claimed, at `-nkvo 1` it falls back to 64/128 exactly as before.
            const int64_t hd = q->ne[0];
            // h1204: 256 is claimed only when the fused node reads a DEVICE-
            // resident K/V. At `-nkvo 1` (host cache) it crosses PCIe and
            // loses decode, so the widening is gated on residency, not just the
            // knob. The same claim also cannot fire at prefill at any width:
            // the n_tok > 1 refusal above sends prefill to the CPU tower
            // (unless GGML_GAUDI_ATTN_PREFILL). `"0"` is the same-binary OFF
            // A/B (off-form semantics: unset/empty = ON).
            const auto fa_root = [](const struct ggml_tensor * t) {
                while (t->view_src != nullptr) { t = t->view_src; }
                return t;
            };
            const auto fa_host = [&](const struct ggml_tensor * t) {
                const struct ggml_tensor * r = fa_root(t);
                return r->buffer != nullptr && ggml_backend_buffer_is_host(r->buffer);
            };
            const bool d256_ok = hd == 256 && !kb.attn_d256_off() &&
                                 !fa_host(k) && !fa_host(v);
            const bool    hd_ok = hd == 64 || hd == 128 || d256_ok;
            if (!hd_ok || k->ne[0] != hd || v->ne[0] != hd) {
                return rej(__LINE__);
            }
            // k/v present {DK, ?, ?} with the KV-row axis and the KV-head axis
            // in either order (llama permutes to {DK, heads, n_kv}; the test's
            // kv_view twin lands as {DK, n_kv, heads}). The mask's dim0 is n_kv,
            // so exactly one of them must equal it and the other must not.
            const bool k_rows1 = k->ne[1] == n_kv && k->ne[2] != n_kv;
            const bool k_rows2 = k->ne[2] == n_kv && k->ne[1] != n_kv;
            const bool v_rows1 = v->ne[1] == n_kv && v->ne[2] != n_kv;
            const bool v_rows2 = v->ne[2] == n_kv && v->ne[1] != n_kv;
            if ((!k_rows1 && !k_rows2) || (!v_rows1 && !v_rows2)) {
                return rej(__LINE__);
            }
            if (k->ne[1] * k->ne[2] != v->ne[1] * v->ne[2]) {
                return rej(__LINE__);
            }
            const int64_t n_head_kv = k->ne[1] * k->ne[2] / n_kv;
            if (n_head_kv <= 0 || n_head % n_head_kv != 0) {
                return rej(__LINE__);
            }
            if (m->ne[2] != 1 || m->ne[3] != 1) {
                return rej(__LINE__);
            }
            float max_bias, softcap;
            memcpy(&max_bias, op->op_params + 1, sizeof(float));
            memcpy(&softcap,  op->op_params + 2, sizeof(float));
            if (kb.claim_trace()) {
                // backing sizes: the FA kernel walks K/V by descriptor strides,
                // so what matters is not ne[] but whether the highest legal
                // index stays inside the tensor's allocation. The 2026-10-30
                // perf fault (h11 item 0) is exactly this question: k[64 65536 8]
                // with nb[2] = 16 MB implies a 128 MB extent against a 64 MB
                // tensor, and the TPC read faults instead of clamping.
                auto extent = [](const ggml_tensor * t) {
                    return (size_t) (t->ne[1] - 1) * t->nb[1] + (size_t) (t->ne[2] - 1) * t->nb[2] +
                           (size_t) t->ne[0] * ggml_element_size(t);
                };
                auto backing = [](const ggml_tensor * t) {
                    return t->buffer != nullptr ? ggml_backend_buffer_get_size(t->buffer) : 0;
                };
                // is this a host-pinned tensor (the -nkvo 1 KV-cache path) and
                // where does it sit inside its buffer? A host map that does not
                // cover the whole extent is the other way a TPC read faults.
                auto kind = [](const ggml_tensor * t) {
                    if (t->buffer == nullptr) {
                        return "none";
                    }
                    return ggml_backend_buffer_is_host(t->buffer) ? "host" : "dev";
                };
                auto off = [](const ggml_tensor * t) {
                    if (t->buffer == nullptr) {
                        return (size_t) 0;
                    }
                    return (size_t) ((const char *) t->data - (const char *) ggml_backend_buffer_get_base(t->buffer));
                };
                GGML_LOG_INFO("ggml-gaudi: fattn cand: q[%lld %lld %lld %lld] k[%lld %lld %lld] v[%lld %lld %lld] "
                              "m[%lld %lld] out[%lld %lld %lld] ntok %lld nh %lld nkv %lld bias %g cap %g "
                              "types %d/%d/%d nb0 %zu/%zu\n",
                              (long long) q->ne[0], (long long) q->ne[1], (long long) q->ne[2], (long long) q->ne[3],
                              (long long) k->ne[0], (long long) k->ne[1], (long long) k->ne[2],
                              (long long) v->ne[0], (long long) v->ne[1], (long long) v->ne[2],
                              (long long) m->ne[0], (long long) m->ne[1],
                              (long long) op->ne[0], (long long) op->ne[1], (long long) op->ne[2],
                              (long long) n_tok, (long long) n_head, (long long) n_kv,
                              max_bias, softcap, (int) q->type, (int) k->type, (int) m->type,
                              q->nb[0], k->nb[0]);
                GGML_LOG_INFO("ggml-gaudi: fattn bytes: k nb[%zu %zu %zu %zu] nbytes %zu extent %zu backing %zu | "
                              "v nb[%zu %zu %zu %zu] nbytes %zu extent %zu backing %zu | m nb[%zu %zu] nbytes %zu "
                              "backing %zu\n",
                              k->nb[0], k->nb[1], k->nb[2], k->nb[3], ggml_nbytes(k), extent(k), backing(k),
                              v->nb[0], v->nb[1], v->nb[2], v->nb[3], ggml_nbytes(v), extent(v), backing(v),
                              m->nb[0], m->nb[1], ggml_nbytes(m), backing(m));
                GGML_LOG_INFO("ggml-gaudi: fattn where: k %s+%zu view %d | v %s+%zu view %d | m %s+%zu view %d\n",
                              kind(k), off(k), k->view_src != nullptr, kind(v), off(v), v->view_src != nullptr,
                              kind(m), off(m), m->view_src != nullptr);
            }
            if (max_bias != 0.0f || softcap != 0.0f) {
                return rej(__LINE__);
            }
            // the kernel walks each row as hd/64 64-lane vectors
            if (q->nb[0] != ggml_element_size(q) || k->nb[0] != ggml_element_size(k) ||
                v->nb[0] != ggml_element_size(v) || m->nb[0] != ggml_element_size(m)) {
                return rej(__LINE__);
            }
            if (op->ne[0] != hd) {
                return rej(__LINE__);
            }
            // ggml_flash_attn_ext's result is {DV, q->ne[2], q->ne[1]} — q's
            // head and token axes in the opposite order. Checking that exact
            // relation keeps the claim layout-agnostic.
            if (op->ne[1] != q->ne[2] || op->ne[2] != q->ne[1]) {
                return rej(__LINE__);
            }
            if (kb.claim_trace()) { GGML_LOG_INFO("ggml-gaudi: fattn CLAIMED\n"); } return ggml_is_contiguous(op);
        }

        // P1b: SET_ROWS, the KV-cache write. src[0] holds the f32 rows,
        // h20: GET_ROWS gather — dst[r, t] = table[r, idx[t]]. Claimed for an
        // f32 table and i32 indices (ggml_get_rows' own contract), one 2-D
        // plane. The quantized-table form (the token embedding, Q4_0 here)
        // dequantizes rows and stays on the CPU: 2 nodes, 20 KB. The gathers
        // this targets are the delta-net's recurrent/conv state slices, which
        // are the 27B decode graph's largest CPU-side byte mover (~224 MB of
        // gathered rows per token over 144 nodes).
        if (op->op == GGML_OP_GET_ROWS) {
            const struct ggml_tensor * table = op->src[0];
            const struct ggml_tensor * idx   = op->src[1];
            if (table == nullptr || idx == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || table->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32) {
                return false;
            }
            if (op->ne[2] != 1 || op->ne[3] != 1 || table->ne[2] != 1 || table->ne[3] != 1) {
                return false;
            }
            if (op->ne[0] != table->ne[0] || op->ne[1] != idx->ne[0] || idx->ne[1] != 1 ||
                idx->ne[2] != 1 || idx->ne[3] != 1) {
                return false;
            }
            return ggml_is_contiguous_rows(table) && ggml_is_contiguous_rows(op) &&
                   ggml_is_contiguous(idx) && table->nb[0] == ggml_element_size(table) &&
                   ggml_row_size(op->type, op->ne[0]) == op->nb[1];
        }

        // h21: CPY — the delta-net's recurrent-state write-back. Claimed only
        // for the form both sides share: f32, dense over the same element count
        // (a flat copy), which is what `ggml_cpy(new_state, cache_view)` builds.
        //
        // h41: OFF by default within the delta claim set. With the GDN kernel
        // fixed, the claimed CPY measured *worse* (pp16 37.40 / tg8 6.43 vs
        // 37.13 / 6.06 with it on the CPU) and it is the one nondeterministic
        // piece: two identical claim runs give different text, while the same
        // runs with CPY on the CPU are byte-identical to the CPU tower.
        //
        // h42: CPY now follows GGML_GAUDI_CLAIM_EXTRA as well (below). At
        // `-nkvo 0` the recurrent cache is device-resident, so the delta
        // tower's state CPY cannot fall back to the host: unclaimed it aborts
        // graph reserve. The comparator arm (EXTRA on, DELTA off) is exactly
        // the case the old delta-only gate made unloadable; DELTA_CPY is now
        // only meaningful for a DELTA-only arm. The h42 conv-state form is
        // also claimed (it has no dense flat equivalent).
        if (op->op == GGML_OP_CPY) {
            // h1479 L3: the conv-state store CPY of the decode conv-update
            // claim (GGML_GAUDI_CONV_UPDATE, default OFF). Claimed explicitly
            // (not only through the device-side residency rule below) so the
            // store always runs its normal device body and keeps the state
            // cache shifted on the device; nothing is elided, so a graph whose
            // weight or consumer does not qualify is unaffected. See
            // gaudi-conv-update-claims.h.
            if ((kb.conv_update() || (kb.conv_fused() && !gaudi_hlthunk_is_stub())) && ggml::gaudi::conv_update_state_cpy_form(op)) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: conv-update state CPY CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            // h42: follow GGML_GAUDI_CLAIM_EXTRA as well. At `-nkvo 0` the
            // recurrent cache is device-resident, so the delta tower's state
            // CPY cannot fall back to the host: unclaimed it aborts graph
            // reserve. The comparator arm (EXTRA on, DELTA off) is exactly the
            // case the old delta-only gate made unloadable. When only DELTA is
            // set, the DELTA_CPY opt-in keeps its old meaning.
            //
            // h279: h42 wrote the residency rule but left it behind the env
            // gate, so at the default env a device-resident state CPY was still
            // refused (it is the row after SCALE in the 27B CLI's `build_rs`).
            // Claim on residency alone: a root that is already in a non-host
            // buffer cannot be moved, and the claim exists precisely to keep a
            // device-resident copy on the device.
            const auto root_of = [](const struct ggml_tensor * t) {
                while (t->view_src != nullptr) { t = t->view_src; }
                return t;
            };
            const auto device_side = [&](const struct ggml_tensor * t) {
                const struct ggml_tensor * r = root_of(t);
                return r->buffer != nullptr && !ggml_backend_buffer_is_host(r->buffer);
            };
            // h1190 bisect: GGML_GAUDI_CLAIM_CPY=0 drops only the EXTRA path
            // (host-side copies); the residency rule still claims device-side
            // copies exactly as at the D cell.
            if ((!kb.claim_extra() || kb.claim_cpy_off()) &&
                !(!kb.claim_delta_off() && kb.claim_delta_cpy()) &&
                !device_side(op)) {
                return false;
            }
            const struct ggml_tensor * a = op->src[0];
            if (a == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
                return false;
            }
            // h42: the claim exists to keep a *device-resident* copy on the
            // device. If either side is host-mapped (the `-nkvo 1` case) the
            // CPU copy is legal -- and it is the deterministic one: h41
            // measured the claimed CPY nondeterministic there. So the gate is
            // residency as well as the env, and an EXTRA arm at `-nkvo 1` is
            // unchanged by this claim.
            //
            // h42: resolve through the view chain -- at supports_op time a
            // view's own `buffer` is still NULL even though its root is
            // allocated, so a null here means "not yet placed", not "on the
            // host". The decision is made on the root: host root -> leave the
            // copy on the CPU (deterministic, the -nkvo 1 case), device root ->
            // claim, unallocated root -> claim (the pre-h42 behaviour).
            // (root_of is defined above the env gate, where h279 needs it.)
            const auto host_side = [&](const struct ggml_tensor * t) {
                const struct ggml_tensor * r = root_of(t);
                return r->buffer != nullptr && ggml_backend_buffer_is_host(r->buffer);
            };
            if (host_side(a) || host_side(op)) {
                return false;
            }
            // h42: a zero-element CPY is legal and must be claimable. A
            // single-sequence decode emits one for `states_extra`
            // ({state_size, 0}) and at `-nkvo 0` its destination is on the
            // device. graph_compute skips empty nodes and the dispatcher
            // returns before building a descriptor, so no kernel ever sees a
            // zero index space.
            if (ggml_nelements(op) != ggml_nelements(a)) {
                return false;
            }
            const size_t es = ggml_element_size(op);
            // h21 form: a flat copy, dense on both sides over the same count
            // (the delta-net recurrent-state write-back).
            if (ggml_is_contiguous(a) && ggml_is_contiguous(op) &&
                a->nb[0] == es && op->nb[0] == es) {
                return true;
            }
            // h42 form: the conv-state update `ggml_cpy(conv_state_last,
            // conv_state_update)`. The source is a view of the concat output
            // with a padded row stride ({K1, C, S}, nb1 = (K1 + T) * 4), the
            // destination is a dense {K1*C, S} view of the conv-state cache.
            // Both live on the device at `-nkvo 0`, so this copy cannot fall
            // back to the host. The copy kernel walks it as
            // {K1, C, S} -> {K1, C, S} with explicit element strides.
            if (a->ne[3] == 1 && op->ne[3] == 1 && op->ne[2] == 1 &&
                a->ne[0] > 0 && a->ne[1] > 0 && a->ne[2] > 0 &&
                op->ne[0] == a->ne[0] * a->ne[1] && op->ne[1] == a->ne[2]) {
                if (a->nb[0] != es || op->nb[0] != es) {
                    return false;
                }
                // the destination must be dense over the flattened row so it
                // can be read back as {K1, C, S} with strides {1, K1, K1*C}
                if (op->nb[1] != (size_t) op->ne[0] * es) {
                    return false;
                }
                // and the source strides must describe a real {K1, C, S} view
                if (a->nb[1] < (size_t) a->ne[0] * es ||
                    a->nb[2] < (size_t) a->ne[1] * a->nb[1]) {
                    return false;
                }
                return true;
            }
            return false;
        }

        // h21: the delta-net recurrence itself (gate form, one state snapshot).
        // Shapes are the ones build_delta_net_fused emits: state {S_v,S_v,H},
        // v {S_v,H,T}, q/k {S_v,H_q/k,T} with H_q/k dividing H, g and beta a
        // scalar per (head, token). The state plane is the whole point — with
        // this claimed, GET_ROWS/SCALE/CPY around it can stay on the device.
        //
        // Opt-in was the h21 ruling: the whole delta-net claim set MEASURED
        // NEGATIVE on the 27B at `-nkvo 1` (host recurrent state) (h21,
        // -p 8 -n 8 -nkvo 1, r=3):
        //   all off            6.10-6.13 tg8   24.4 pp8
        //   GDN only           5.10            19.6
        //   GDN+CPY            5.36            22.0
        //   GDN+CPY+GET_ROWS   5.40            18.5
        //   the full set       4.71            18.7
        //   GDN, body EMPTY    4.72            20.1   <- kernel is not the cost
        // The kernel itself is free (an empty body runs the full set within
        // noise of the real one); at `-nkvo 1` the cost is the state plane's
        // crossing per claimed op, ~0.5 ms per layer over 49 layers.
        // h1204 flips this default ON, but only where it pays: the claim is
        // now gated to DECODE (token axis == 1) on a DEVICE-resident state, so
        // the `-nkvo 1` path this table measured stays exactly as it was
        // (residency gate below), while the device-KV default gets the claim
        // -- the delta cell is the best decode configuration measured there
        // (item 0, -nkvo 0: tg16 9.83 -> 13.88, +41 %). The prefill cost of the
        // ungated claim (-9.5 % pp512) is removed by the token-axis gate.
        if (op->op == GGML_OP_GATED_DELTA_NET) {
            // h36 item 1: the block needs the op on the device -- llama.cpp's
            // fused-op resolver disables the fused GDN when this claim is off
            // (the decomposed path emits no GATED_DELTA_NET at all).
            // h1204: default-ON. `"0"` is the same-binary OFF A/B (off-form
            // semantics: unset/empty = ON); the delta-net block switch still
            // overrides it on.
            if (kb.claim_delta_off() && !gaudi_gdn_block_enabled()) {
                return false;
            }
            const struct ggml_tensor * q    = op->src[0];
            const struct ggml_tensor * k    = op->src[1];
            const struct ggml_tensor * v    = op->src[2];
            const struct ggml_tensor * g    = op->src[3];
            const struct ggml_tensor * beta = op->src[4];
            const struct ggml_tensor * st   = op->src[5];
            if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr ||
                st == nullptr) {
                return false;
            }
            // Replay GDN (src[6..9] = pend_k/pend_v/pend_gb/n_rep, with
            // op_params[1] = n_pend and op_params[2] = keep) must stay on the
            // reference CPU path: this backend ignores the replay operands
            // and would silently skip the pending-token replay. Refuse any
            // replay operand (ggml_gated_delta_net_ext sets all four or none).
            if (op->src[6] != nullptr || op->src[7] != nullptr || op->src[8] != nullptr ||
                op->src[9] != nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
                v->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 ||
                st->type != GGML_TYPE_F32) {
                return false;
            }
            int32_t snapshots = 1;
            memcpy(&snapshots, op->op_params, sizeof(snapshots));
            if (snapshots != 1) {
                return false;  // the kernel writes the final snapshot only
            }
            const int64_t sv = st->ne[0];
            const int64_t hv = v->ne[1];
            const int64_t nt = v->ne[2];
            // h1204: the delta-net claim is a strict DECODE claim. Two shape
            // gates, both must hold, and both leave the refused path exactly
            // where the claim-off placement puts it (the CPU GATED_DELTA_NET):
            //
            //  * token axis == 1. At prefill (nt = prompt length) the device
            //    body walks the token axis serially and is slower than the CPU
            //    op it replaces -- the delta cell's measured -9.5 % pp512 (h1204
            //    item 0, -nkvo 0: 103.37 -> 93.54 t/s). Refusing nt > 1 restores
            //    prefill, bit-identical to the claim-off arm.
            //  * state device-resident. At -nkvo 1 the recurrent state is host
            //    mapped and the device body pays PCIe per token (h21: GDN-only
            //    tg8 5.10 vs all-off 6.10). Refusing a host root keeps the
            //    host-KV ladder byte-identical to today.
            if (nt != 1) {
                return false;
            }
            {
                const struct ggml_tensor * r = st;
                while (r->view_src != nullptr) { r = r->view_src; }
                if (r->buffer != nullptr && ggml_backend_buffer_is_host(r->buffer)) {
                    return false;
                }
            }
            if (sv <= 0 || (sv % 64) != 0 || sv > 128 || hv <= 0 || nt <= 0) {
                return false;
            }
            if (v->ne[0] != sv || v->ne[3] != 1 || v->ne[1] % q->ne[1] != 0 || v->ne[1] % k->ne[1] != 0) {
                return false;
            }
            if (q->ne[0] != sv || k->ne[0] != sv || q->ne[2] != nt || k->ne[2] != nt ||
                q->ne[3] != 1 || k->ne[3] != 1) {
                return false;
            }
            if (g->ne[0] != 1 || g->ne[1] != hv || g->ne[2] != nt || g->ne[3] != 1) {
                return false;
            }
            if (beta->ne[0] != 1 || beta->ne[1] != hv || beta->ne[2] != nt || beta->ne[3] != 1) {
                return false;
            }
            if (st->ne[1] != sv || st->ne[2] != hv || st->ne[3] != 1) {
                return false;
            }
            // q/k/v are views of the conv output: dense rows, padded row stride
            return ggml_is_contiguous_rows(q) && ggml_is_contiguous_rows(k) &&
                   ggml_is_contiguous_rows(v) && ggml_is_contiguous(g) && ggml_is_contiguous(beta) &&
                   ggml_is_contiguous(st) && ggml_is_contiguous(op);
        }

        // src[1] the i64 destination rows, src[2] the cache the result views.
        // Claimed for f16/f32 caches with a 64-multiple row width (the kernel
        // writes whole 64-lane blocks and predicates only the tail); the
        // v_trans element-row form (ne0 == 1) stays on the CPU, as does the
        // i32-index variant. A padded destination (row stride > row bytes) is
        // the Qwen4 indexer layout: each cache row stores key | pooled key side
        // by side, so the pooled view is the second half of a 256-element row.
        // That form is GGML_GAUDI_SET_ROWS_STRIDED (default ON, "0" opts out);
        // a dense destination keeps the shipped answer. The claim
        // reads layout only (never a buffer), so the scheduler's unallocated
        // and allocated passes always agree.
        if (op->op == GGML_OP_SET_ROWS) {
            if (!host_buft_on()) {
                return false;
            }
            const struct ggml_tensor * rows  = op->src[0];
            const struct ggml_tensor * idx   = op->src[1];
            const struct ggml_tensor * cache = op->src[2];
            if (rows == nullptr || idx == nullptr || cache == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
                return false;
            }
            if (rows->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I64) {
                return false;
            }
            if (rows->ne[0] != op->ne[0] || rows->ne[2] != op->ne[2] || rows->ne[3] != op->ne[3]) {
                return false;
            }
            if (idx->ne[0] != rows->ne[1] || idx->ne[1] != op->ne[2] || idx->ne[2] != op->ne[3]) {
                return false;
            }
            // one 2-D plane only: the kernel scatters rows into a single
            // {width, n_kv} cache. The multi-plane form (test-backend-ops'
            // ne2/ne3 > 1 cases) broadcasts the index list over planes and
            // stays on the CPU; llama's cache is {n_embd, kv_size, n_stream}
            // with n_stream == 1, i.e. exactly one plane.
            if (op->ne[2] != 1 || op->ne[3] != 1 || rows->ne[2] != 1 || rows->ne[3] != 1) {
                return false;
            }
            if (op->ne[0] < 64 || (op->ne[0] % 64) != 0) {
                return false;
            }
            const size_t row_bytes = ggml_row_size(op->type, op->ne[0]);
            const size_t es        = ggml_element_size(op);
            if (op->nb[1] < row_bytes) {
                return false;
            }
            if (op->nb[1] != row_bytes) {
                // padded destination: opt-in, whole elements, and the element
                // stride must fit the descriptor's uint32_t stride field.
                // nb[1] >= row_bytes keeps the written rows disjoint. The row
                // must also be a whole number of 128-lane stores: the kernel's
                // partial-store branch (any other width) is only documented for
                // dim0, so a padded destination of such a width is not claimed.
                if (!kb.set_rows_strided() || (op->nb[1] % es) != 0 ||
                    op->nb[1] / es > (size_t) UINT32_MAX || (op->ne[0] % 128) != 0) {
                    return false;
                }
            }
            return ggml_is_contiguous_rows(rows) && ggml_is_contiguous_rows(op) &&
                   ggml_is_contiguous(idx) && rows->nb[0] == ggml_element_size(rows) &&
                   rows->nb[1] == ggml_row_size(rows->type, rows->ne[0]);
        }

        // h54: GGML_OP_CONCAT along dim 0 — the dense (dim0-contiguous) form.
        //
        // The delta tower feeds `ggml_transpose(qkv)` as src1 (logical
        // {n_tok, channels}, dim0 stride = the full 10 240-wide row at
        // prefill), and that form is NOT claimable: the TPC tensor unit does
        // not walk a non-unit dim0 stride — card-measured "63 of 64 k-terms
        // read back 0" (kernels/gemv_lanes_gaudi2.c:11-15, the K5 repack rule
        // in gaudi-ops.cpp:50-52) — so a 64-lane run along tokens would read
        // dense garbage. h54's sim reproduced it exactly (element 0 right,
        // element 1 wrong). Only dims 1..4 are readable with an explicit
        // stride; dim0 must be the element size, which is what the gate below
        // requires. The model's conv-state concat therefore falls back to the
        // CPU until a shuffle-based transpose kernel exists (h54 Option 3).
        //
        // Opt-in with the same switch as SCALE/UNARY: `-nkvo 0` needs it and
        // the shipped default keeps the CPU op.
        if (op->op == GGML_OP_CONCAT) {
            if (kb.claim_concat_off()) {
                return false;
            }
            // h1479 L3: the conv-state prepend CONCAT of the decode conv-update
            // claim (GGML_GAUDI_CONV_UPDATE, default OFF). Claimed so its two
            // device sources stay off the host (no d2h) and its normal body
            // always materialises the concatenated window on the device; the
            // update kernel reads that window. Decode only: the form predicates
            // fix the token row to one token and the state to {3, ch, 1}.
            if ((kb.conv_update() || (kb.conv_fused() && !gaudi_hlthunk_is_stub())) && ggml::gaudi::conv_update_concat_form(op)) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: conv-update CONCAT CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            // h1443: the NARROW decode-only CONCAT claim. Deliberately separate
            // from the broad GGML_GAUDI_CONCAT_DECODE knob: that knob also
            // opens the SSM_CONV branch below (concat_decode_on() at :3248),
            // which makes the loader's 512-token SSM_CONV placement probe fail
            // and drops blk.N.ssm_conv1d.weight to a CPU_Mapped buffer. This
            // knob claims CONCAT alone; the predicate (gaudi-h1443-claims.h)
            // admits exactly the 10 indexer packed-row islands of the Qwen4
            // decode graph (the 31 conv-state/PLE prepends are refused: their
            // transposed source has a non-unit dim0 stride the tensor unit
            // cannot walk; card run 2026-12-23), and the existing exact body
            // (kernels/concat_f32_gaudi2.c) is reused through the same handler.
            if (kb.claim_concat_decode() &&
                ggml::gaudi::concat_decode_claim_refusal(op) == nullptr) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: CONCAT decode-form CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            if (!kb.claim_extra() && !gaudi_gdn_block_enabled() &&
                !concat_decode_on()) {
                return false;
            }
            const struct ggml_tensor * a = op->src[0];
            const struct ggml_tensor * b = op->src[1];
            if (a == nullptr || b == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
                return false;
            }
            int32_t dim = -1;
            memcpy(&dim, op->op_params, sizeof(dim));
            if (dim != 0) {
                return false;
            }
            // the kernel writes the freshly allocated dst as a dense tensor
            if (!ggml_is_contiguous(op)) {
                return false;
            }
            // dim0 is the only axis the tensor unit cannot walk with a stride,
            // so both sources must be contiguous along it (f32 element size).
            // h1293: an extent of 1 is never stepped -- the dispatch pins its
            // stride to 0 -- and at prefill ne[0] > 1 keeps the CPU conv.
            if ((a->nb[0] != 4 && !(concat_decode_on() && a->ne[0] == 1)) ||
                (b->nb[0] != 4 && !(concat_decode_on() && b->ne[0] == 1))) {
                return false;
            }
            // dims 1..4 are carried as explicit element strides; a byte stride
            // that is not a whole number of f32s cannot be described
            for (int i = 1; i < GGML_MAX_DIMS; i++) {
                if ((a->nb[i] % 4) != 0 || (b->nb[i] % 4) != 0) {
                    return false;
                }
            }
            return true;
        }

        // h1180: GGML_OP_SSM_CONV — the delta layer's depthwise conv. Behind
        // the CLAIM_EXTRA family with its own sub-switch so the A/B cell can
        // turn THIS claim off alone (GGML_GAUDI_CLAIM_SSM_CONV=0) while the
        // rest of the family stays on; the plan's pair is one binary, two envs.
        //
        // The body is 64-lane f32 with a fixed four-tap window (d_conv == 4,
        // the GDN standard and the 27B's own value) and a 16x16 register
        // transpose between the time-major input and the channel-major output;
        // that fixes the shape contract below. Non-4 tap counts stay on the CPU.
        if (op->op == GGML_OP_SSM_CONV) {
            // h1479 L3: the decode conv-update claim (GGML_GAUDI_CONV_UPDATE,
            // default OFF): dispatches the update kernel
            // (kernels/ssm_conv_update_f32_gaudi2.c) for the conv over the
            // claimed CONCAT's window. Decode only and dense f32 {4, ch} weight
            // only: the form predicate in gaudi-conv-update-claims.h refuses
            // prefill (the concatenated token row would have ne0 > 1), a
            // host-resident state, and any other weight, in which case the
            // ordinary path runs untouched (nothing is elided).
            if ((kb.conv_update() || (kb.conv_fused() && !gaudi_hlthunk_is_stub())) && ggml::gaudi::conv_update_ssm_conv_form(op)) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: conv-update SSM_CONV CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            // h1293: the decode-only knob admits this claim too; the gate
            // below keeps prefill on the CPU.
            if ((!kb.claim_extra() && !concat_decode_on()) ||
                kb.claim_ssm_conv_off()) {
                return false;
            }
            const struct ggml_tensor * sx = op->src[0];
            const struct ggml_tensor * c  = op->src[1];
            if (sx == nullptr || c == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || sx->type != GGML_TYPE_F32 ||
                c->type != GGML_TYPE_F32) {
                return false;
            }
            if (c->ne[0] != 4) {
                return false;
            }
            // the body walks sx along dim0 (time) and dst along dim0 (channels)
            // with packed strides, and derives n_t from sx's dim0
            if (!ggml_is_contiguous(sx) || !ggml_is_contiguous(c) || !ggml_is_contiguous(op)) {
                return false;
            }
            if (sx->ne[1] != c->ne[1] || op->ne[0] != sx->ne[1]) {
                return false;
            }
            if (op->ne[1] != sx->ne[0] - c->ne[0] + 1) {
                return false;
            }
            if (op->ne[0] < 1 || op->ne[1] < 1 || op->ne[2] < 1) {
                return false;
            }
            // h1293: under the new knob, decode only -- the body's index space is
            // n_tok-independent (h1182), so claiming prefill serialises it
            // (-21 % pp512, h1192). CLAIM_EXTRA alone keeps its own answer.
            if (concat_decode_on() && op->ne[1] != 1) {
                return false;
            }
            return true;
        }

        // h1187: GGML_OP_FILL — the post-merge recurrent-state zero-init.
        // `src/llama-graph.cpp` now emits `ggml_fill_inplace(state_zero, 0.0f)`
        // for the delta-net state and the scheduler pre-allocates the
        // destination as a GAUDI0 view, so the fill has to execute on this
        // backend; unclaimed it aborts `sched_reserve` (rc=134, before any
        // test). ggml_fill_impl already restricts the op to contiguous F32/F16,
        // and the 27B emits F32 (`recurrent_type_s == GGML_TYPE_F32`,
        // llama-model.cpp) with c == 0.0f. Claim exactly that contract —
        // contiguous F32/F16 in/out, same element count — and nothing wider.
        // The constant is written by the dispatch (a device/host memset for
        // c == 0, a filled staging copy otherwise), so no TPC body is needed.
        if (op->op == GGML_OP_FILL) {
            const struct ggml_tensor * a = op->src[0];
            if (a == nullptr) {
                return false;
            }
            if ((op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) || op->type != a->type) {
                return false;
            }
            if (ggml_nelements(op) != ggml_nelements(a)) {
                return false;
            }
            return ggml_is_contiguous(op) && ggml_is_contiguous(a);
        }

        // h1441: GGML_OP_CONT — the attention gate's densify
        // (qwen4exp.cpp:1336-1340: ggml_cont_2d of the gate view of
        // Qcur_full). Pure strided element copy: the shipped copy_f32 body
        // with explicit element strides, bit-exact to the CPU cont. Decode
        // only; GGML_GAUDI_CLAIM_CONT_ATTN, default ON, `=0` off. The
        // form predicate (gaudi-h1441-claims.h) admits exactly this 3-D -> 2-D
        // packed Q+gate view and nothing the h1431 2-D candidate admits.
        if (op->op == GGML_OP_CONT) {
            // h1441: the attention gate's densify (qwen4exp.cpp:1336-1340:
            // ggml_cont_2d of the gate view of Qcur_full). Pure strided
            // element copy: the shipped copy_f32 body with explicit element
            // strides, bit-exact to the CPU cont. Decode only;
            // GGML_GAUDI_CLAIM_CONT_ATTN, default ON, `=0` off. Its form predicate
            // admits exactly this 3-D -> 2-D packed Q+gate view; the 2-D
            // stream-mean predicate below admits the disjoint 2-D same-shape
            // form (the two predicates cannot both admit one node).
            if (kb.claim_cont_attn() && !gaudi_hlthunk_is_stub() &&
                ggml::gaudi::cont_attn_claim_refusal(op) == nullptr) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: CONT attention-gate CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            // h1443 (port of the h1431 candidate): GGML_OP_CONT — the
            // hyper-connection stream mean's densify (`mixed =
            // ggml_cont(view_2d(gated, 2048, 1, row*hc))`), one single-op CPU
            // island per layer mix (81 per decode token), producer and
            // consumer both GAUDI. GGML_GAUDI_CLAIM_CONT, default ON, `=0` off.
            // The form predicate and its contract live in
            // gaudi-cont-claim.h; the dispatch reuses the shipped strided f32
            // copy body (ggml_copy_f32, gaudi-ops.cpp desc_copy_2d), which the
            // CI stub's mock launcher CPU-computes, so no stub guard here.
            if (kb.claim_cont() && ggml::gaudi::cont_claim_refusal(op) == nullptr) {
                if (kb.claim_trace()) {
                    GGML_LOG_INFO("ggml-gaudi: CONT stream-mean CLAIMED (%s)\n", op->name);
                }
                return true;
            }
            return false;
        }

        // h1441: GGML_OP_DSV4_HC_POST — the fused hyper-connection combine
        // (`ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr)`,
        // qwen4exp.cpp:451-479). GGML_GAUDI_HC_POST, default ON, `=0` off. The
        // gate admits every n_tokens: the resolve probe builds the
        // graph at n_tokens_per_seq * n_seqs, so a decode-only claim could
        // pass the probe and still leave prefill on the CPU. Form predicate
        // in gaudi-h1441-claims.h; dispatch in gaudi-ops.cpp.
        if (op->op == GGML_OP_DSV4_HC_POST) {
            if (!kb.hc_post() || gaudi_hlthunk_is_stub() ||
                ggml::gaudi::hc_post_claim_refusal(op) != nullptr) {
                return false;
            }
            if (kb.claim_trace()) {
                GGML_LOG_INFO("ggml-gaudi: DSV4_HC_POST CLAIMED (%s)\n", op->name);
            }
            return true;
        }

        // h1451 Stage A: the Qwen4-35B-A3B MoE router's SUM_ROWS / CLAMP / DIV
        // chain. GGML_GAUDI_ROUTER_NORM_EXACT, default ON (`=0` off), off
        // below the knob; the shared form predicate (gaudi-router-claim.h)
        // admits only the exact decode shapes/params of the 40 C72 islands and
        // refuses prefill, other shapes, other clamp bounds and non-f32.
        if (op->op == GGML_OP_SUM_ROWS || op->op == GGML_OP_CLAMP || op->op == GGML_OP_DIV) {
            if (!kb.router_norm_exact() || gaudi_hlthunk_is_stub() ||
                ggml::gaudi::router_norm_claim_refusal(op) != nullptr) {
                return false;
            }
            if (kb.claim_trace()) {
                GGML_LOG_INFO("ggml-gaudi: router norm CLAIMED (%s)\n", op->name);
            }
            return true;
        }

        if (op->op != GGML_OP_ADD) {
            return false;
        }

        const struct ggml_tensor * a = op->src[0];
        const struct ggml_tensor * b = op->src[1];
        if (a == nullptr || b == nullptr) {
            return false;
        }

        if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
            return false;
        }

        // same-shape, or (h36 item 1) the delta tower's rank-1 broadcast form
        // when the GDN block is on -- the broadcast ADD is one op inside a
        // fused tower there, and ggml_add_bcast_f32 is its fallback.
        if (ggml_nelements(op) != ggml_nelements(a)) {
            return false;
        }
        const bool bc = b->ne[0] == a->ne[0] && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1;
        // h70: a broadcast operand is strictly smaller than the result. At
        // ne[1] == 1 a same-shape residual ADD ({5120,1,1,1} + {5120,1,1,1},
        // 5120 = 80 * 64) also satisfied `bc`, which is why the decode graph
        // kept 128 of them on the CPU.
        const bool strict_bcast = bc && ggml_nelements(b) < ggml_nelements(a);
        if (strict_bcast) {
            // h198: the bcast body is the block's fallback, so the claim is
            // legal outside the block behind the strict A/B knob.
            if (!gaudi_gdn_block_enabled() && !add_bcast_enabled()) {
                return false; // the delta tower's true rank-1 broadcast
            }
        } else {
            if (ggml_nelements(op) != ggml_nelements(b)) {
                return false; // neither broadcast nor same-shape
            }
            // h70: the dense add_f32 dispatch stores whole 64-lane groups
            // (index_space[0] = (nelements + 63) / 64), so an odd-sized
            // same-shape ADD would write past its output: the 48-element
            // alpha + ssm_dt.bias form stays on the CPU.
            // h115/D16: unless the tail body is selected -- it predicates the
            // last group's store, so the same op is offered to the device.
            if (ggml_nelements(op) % 64 != 0 && !gaudi_add_tail_enabled()) {
                return false;
            }
        }

        return ggml_is_contiguous(op) && ggml_is_contiguous(a) &&
               (strict_bcast || ggml_is_contiguous(b));
    }

    static const ggml_backend_device_i iface;
};

const ggml_backend_device_i ggml_backend_gaudi_device_impl::iface = {
    /* .get_name                = */ ggml_backend_gaudi_device_impl::get_name,
    /* .get_description         = */ ggml_backend_gaudi_device_impl::get_description,
    /* .get_memory              = */ ggml_backend_gaudi_device_impl::get_memory,
    /* .get_type                = */ ggml_backend_gaudi_device_impl::get_type,
    /* .get_props               = */ ggml_backend_gaudi_device_impl::get_props,
    /* .init_backend            = */ ggml_backend_gaudi_device_impl::init_backend,
    /* .get_buffer_type         = */ ggml_backend_gaudi_device_impl::get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_gaudi_device_impl::get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,  // not supported
    /* .supports_op             = */ ggml_backend_gaudi_device_impl::supports_op,
    /* .supports_buft           = */ ggml_backend_gaudi_device_impl::supports_buft,
    /* .offload_op              = */ NULL,  // nothing to offload yet
    /* .event_new               = */ NULL,  // events not supported (caps.events = false)
    /* .event_free              = */ NULL,
    /* .event_synchronize       = */ NULL,
};

// buffer allocation needs each device's hlthunk fd (forward-declared above)
static int ggml_gaudi_device_fd(int32_t device) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_gaudi_reg(), device);

    return ggml_backend_gaudi_device_impl::from_dev(dev)->fd;
}

// h1364b: the active backend launcher per device fd, so the set_tensor load
// hook can run the TPC dequant kernel at load without a backend pointer. One
// function-local static table (no file-scope global); registered in the
// context constructor, removed in free().
namespace {
struct load_launcher_registry {
    std::mutex                                    mu;
    std::unordered_map<int, ggml::gaudi::launcher *> by_fd;
};
load_launcher_registry & load_launchers() {
    // Design S: never deleted. The device destructor (running while the
    // process-lifetime device registry is destroyed at exit) erases its fd from
    // this map, after a function-local static constructed later in the run
    // would already be gone. One intentionally leaked singleton, like
    // env_snapshot::instance().
    static load_launcher_registry * const r = new load_launcher_registry();
    return *r;
}
}  // namespace

static void ggml_gaudi_register_load_launcher(int fd, ggml::gaudi::launcher * l) {
    if (fd < 0 || l == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(load_launchers().mu);
    load_launchers().by_fd[fd] = l;
}

static void ggml_gaudi_unregister_load_launcher(int fd, ggml::gaudi::launcher * l) {
    std::lock_guard<std::mutex> lock(load_launchers().mu);
    auto it = load_launchers().by_fd.find(fd);
    if (it != load_launchers().by_fd.end() && it->second == l) {
        load_launchers().by_fd.erase(it);
    }
}

static ggml::gaudi::launcher * ggml_gaudi_load_launcher(int fd) {
    if (fd < 0) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(load_launchers().mu);
        auto & by_fd = load_launchers().by_fd;
        auto   it    = by_fd.find(fd);
        if (it != by_fd.end()) {
            return it->second;
        }
    }
    // Design S (default): a miss resolves to the device's ONE shared launcher,
    // the same instance every context on the device borrows. Release the
    // load-map lock first: gaudi_shared_launcher_for_device() takes the device
    // launch slot and then re-takes this map as a leaf (lock order:
    // launch_slot.mu -> load_launchers().mu, never the reverse).
    if (gaudi_shared_launcher_enabled()) {
        ggml_backend_gaudi_device_impl * impl = gaudi_device_for_fd(fd);
        if (impl != nullptr) {
            std::shared_ptr<ggml::gaudi::launcher> l = gaudi_shared_launcher_for_device(impl);
            return l.get();  // the device slot keeps it alive; by_fd[fd] now maps to it
        }
    }
    // h1364b (GGML_GAUDI_SHARED_LAUNCHER=0 opt-out, or an fd with no device
    // impl): model weights arrive through set_tensor BEFORE any backend
    // context (and its launcher) exists, so create the historical private
    // launcher on the shared fd for the load hook's TPC dequant; a backend
    // context registers here when it is created and takes over. A mock
    // launcher (no real device) is refused and the host builder runs instead.
    ggml::gaudi::launcher * l = ggml::gaudi::create_launcher(ggml::gaudi::launch_mode::AUTO, fd);
    if (l == nullptr || !l->real_device()) {
        delete l;
        l = nullptr;
    }
    std::lock_guard<std::mutex> lock(load_launchers().mu);
    auto &                      by_fd = load_launchers().by_fd;
    auto                        it    = by_fd.find(fd);
    if (it != by_fd.end()) {
        // Another thread published an entry while the launcher was being
        // built; drop ours (it never entered the launcher registry).
        if (it->second != l) {
            delete l;
        }
        return it->second;
    }
    by_fd[fd] = l;
    return l;
}

// D17: the device object's repack arena (forward-declared above). One per
// device; the fd is opened once by the device object, so this replaces the old
// map keyed by fd.
static ggml::gaudi::gaudi_arena * ggml_gaudi_device_repack(int32_t device) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_gaudi_reg(), device);

    return dev != nullptr ? &ggml_backend_gaudi_device_impl::from_dev(dev)->repack : nullptr;
}

// h700: the device's scal operand shim (null seam-off, so alloc_buffer takes the
// hlthunk branch). Same registry lookup as the fd/arena accessors.
static ggml::gaudi::scal_operands * ggml_gaudi_device_scal(int32_t device) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_gaudi_reg(), device);

    return dev != nullptr ? ggml_backend_gaudi_device_impl::from_dev(dev)->scal_ops.get() : nullptr;
}

// D6: the device's invalidation hub (one per device object; process-lifetime).
static ggml::gaudi::gaudi_dispatch_hub * ggml_gaudi_device_hub(int32_t device) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_gaudi_reg(), device);

    return dev != nullptr ? &ggml_backend_gaudi_device_impl::from_dev(dev)->hub : nullptr;
}

// The Gaudi host buffer type is a stateless singleton with no device of its
// own, so a host-buffer write/free notifies every device's hub.
static std::vector<ggml::gaudi::gaudi_dispatch_hub *> ggml_gaudi_device_hubs_all() {
    std::vector<ggml::gaudi::gaudi_dispatch_hub *> hubs;
    const int32_t                                  n = ggml_gaudi_info().device_count;
    for (int32_t i = 0; i < n; ++i) {
        if (auto * h = ggml_gaudi_device_hub(i)) {
            hubs.push_back(h);
        }
    }
    return hubs;
}

// h272: proc-address form of the device fd, for the recreate driver. The fd is
// process-lifetime (owned by the device impl above), so it is stable across
// context create/destroy cycles.
static int gaudi_device_fd_proc(int32_t device) {
    return ggml_gaudi_device_fd(device);
}

// h272/D17: the arena diagnostics the recreate driver reads through proc
// addresses. Defined after the registry (they walk the device objects, each of
// which now owns its arena).
static void     gaudi_proc_arena_stats(int * fds, int * chunks);
static uint64_t gaudi_proc_arena_chunks(int fd);
static int      gaudi_proc_arena_contexts(int fd);
static uint64_t gaudi_proc_arena_touch(int fd);

// backend reg
//
// One-time registry initialization runs in the constructor; the function-local
// static in ggml_backend_gaudi_reg() gives thread-safe single construction
// (C++ magic statics), so no mutex/flag dance is needed. The interface vtable
// and its accessors are members of the registry class — accessor bodies
// defined in-class are compiled in complete-class context, so no
// declaration-order gymnastics are required. Devices are held by unique_ptr:
// each ggml_backend_device embeds a self-pointer (context = &impl), so their
// addresses must stay stable.
struct ggml_backend_gaudi_reg_context {
    ggml_backend_reg                                             reg;  // handed out as a non-const handle, so not const
    std::vector<std::unique_ptr<ggml_backend_gaudi_device_impl>> devices;

    ggml_backend_gaudi_reg_context() :
        reg(ggml_backend_reg{ /* .api_version = */ GGML_BACKEND_API_VERSION,
                              /* .iface       = */ iface,
                              /* .context     = */ this }) {
        // Design S: construct the launcher registry BEFORE this object
        // completes construction, so it is destroyed AFTER the device objects
        // (reverse completion order). The device destructor unregisters its
        // shared launcher from this registry (and ~hlthunk_launcher drains and
        // reports through timing + the host-map census), all of which are
        // function-local singletons that would otherwise be constructed after
        // this registry and destroyed before the device destructor runs.
        (void) ggml::gaudi::launcher_registry();
        (void) ggml::gaudi::timing::get();
        (void) ggml::gaudi::gaudi_host_map_count();
        for (int32_t i = 0; i < ggml_gaudi_info().device_count; i++) {
            devices.push_back(std::make_unique<ggml_backend_gaudi_device_impl>(i, &reg));
        }
    }

    static ggml_backend_gaudi_reg_context * from_reg(ggml_backend_reg_t reg) {
        return (ggml_backend_gaudi_reg_context *) reg->context;
    }

    static const char * get_name(ggml_backend_reg_t reg) {
        GGML_UNUSED(reg);

        return GGML_GAUDI_NAME;
    }

    static size_t get_device_count(ggml_backend_reg_t reg) { return from_reg(reg)->devices.size(); }

    static ggml_backend_dev_t get_device(ggml_backend_reg_t reg, size_t index) {
        ggml_backend_gaudi_reg_context * ctx = from_reg(reg);

        GGML_ASSERT(index < ctx->devices.size());

        return &ctx->devices[index]->dev;
    }

    static void * get_proc_address(ggml_backend_reg_t reg, const char * name) {
        GGML_UNUSED(reg);
        // h37: the fused delta-net block reads the tower's raw projections at
        // the GDN. Keeping them live is a graph-level job (extra srcs on the
        // GDN), which only llama.cpp can do, so the backend advertises the
        // feature and core opts in. It follows the same switch as the claim.
        if (strcmp(name, "ggml_backend_gdn_block_supported") == 0) {
            return (void *) gaudi_gdn_block_enabled;
        }

        // h272/D17: arena diagnostics for the recreate driver. These are
        // function pointers obtained through the public registry surface, like
        // the GDN probe above; the driver calls them after init / before free.
        if (strcmp(name, "ggml_backend_gaudi_arena_stats") == 0) {
            return (void *) gaudi_proc_arena_stats;
        }
        if (strcmp(name, "ggml_backend_gaudi_arena_chunks") == 0) {
            return (void *) gaudi_proc_arena_chunks;
        }
        if (strcmp(name, "ggml_backend_gaudi_arena_contexts") == 0) {
            return (void *) gaudi_proc_arena_contexts;
        }
        if (strcmp(name, "ggml_backend_gaudi_arena_touch") == 0) {
            return (void *) gaudi_proc_arena_touch;
        }
        if (strcmp(name, "ggml_backend_gaudi_device_fd") == 0) {
            return (void *) gaudi_device_fd_proc;
        }

        // h1403: the backend feature list. NATIVE_FP8 is advertised while
        // GGML_GAUDI_FP8 is ON (default ON since h1411; the knob is parsed once
        // in backend_knobs, and the literal GGML_GAUDI_FP8=0 hides the feature),
        // so test-backend-ops' relaxed 5e-3 NMSE gate for F8 cases applies by
        // default; an explicit GGML_GAUDI_FP8=0 reports an empty list.
        if (strcmp(name, "ggml_backend_get_features") == 0) {
            return (void *) gaudi_get_features;
        }

        // reserved for future use
        return nullptr;
    }

    static ggml_backend_feature * gaudi_get_features(ggml_backend_reg_t reg) {
        GGML_UNUSED(reg);
        static ggml_backend_feature fp8_on[]  = { { "NATIVE_FP8", "1" }, { nullptr, nullptr } };
        static ggml_backend_feature fp8_off[] = { { nullptr, nullptr } };
        return ggml::gaudi::backend_knobs::instance().fp8() ? fp8_on : fp8_off;
    }

    static const ggml_backend_reg_i iface;
};

const ggml_backend_reg_i ggml_backend_gaudi_reg_context::iface = {
    /* .get_name          = */ ggml_backend_gaudi_reg_context::get_name,
    /* .get_device_count  = */ ggml_backend_gaudi_reg_context::get_device_count,
    /* .get_device        = */ ggml_backend_gaudi_reg_context::get_device,
    /* .get_proc_address  = */ ggml_backend_gaudi_reg_context::get_proc_address,
};

// D17: arena diagnostics over the device objects (each owns its arena). The
// recreate driver receives the fd and looks the device up by it; the number of
// devices is tiny, so a linear scan is not a container of its own.
static ggml_backend_gaudi_device_impl * gaudi_device_for_fd(int fd) {
    auto * r = ggml_backend_gaudi_reg_context::from_reg(ggml_backend_gaudi_reg());
    if (r == nullptr || fd < 0) {
        return nullptr;
    }
    for (auto & d : r->devices) {
        if (d != nullptr && d->fd == fd) {
            return d.get();
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Design S: per-device shared launcher helpers.
//
// Lock hierarchy (strict, no reverse path anywhere):
//   device launch_slot.mu  ->  load_launchers().mu  (leaf)
//   device launch_slot.mu  ->  arena mu  (existing launcher/repack order)
//   device launch_slot.mu  ->  launcher_registry()  (unsynchronized vector;
//                                                     only touched under the
//                                                     slot mutex here)
// launch_slot.mu is a recursive_mutex: a buffer callback (drain / materialise)
// may re-enter from inside graph_compute on the same thread, and nested
// synchronize() calls are legal. load_launchers().mu never calls out while
// held, so it can never acquire a slot mutex.
// ---------------------------------------------------------------------------

static bool gaudi_shared_launcher_enabled() {
    // GGML_GAUDI_SHARED_LAUNCHER: default ON (one launcher per device, shared
    // by every context). Exactly "0" opts out and restores the historical
    // per-context private launcher (bisect knob). Read once per process, at
    // construction time of the first device's launcher / context — never on a
    // per-pass or per-launch path.
    static const bool on = []() {
        const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_SHARED_LAUNCHER");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

static ggml_backend_gaudi_device_impl * gaudi_device_impl_for_device(int32_t device) {
    if (device < 0) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_gaudi_reg();
    if (reg == nullptr || (size_t) device >= ggml_backend_reg_dev_count(reg)) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, (size_t) device);
    if (dev == nullptr || dev->context == nullptr) {
        return nullptr;
    }
    return ggml_backend_gaudi_device_impl::from_dev(dev);
}

static std::recursive_mutex & gaudi_device_launch_mu_for_device(int32_t device) {
    ggml_backend_gaudi_device_impl * impl = gaudi_device_impl_for_device(device);
    if (impl != nullptr) {
        return impl->launch_slot.mu;
    }
    // Unreachable through ggml_backend_gaudi_init (the registry owns one impl
    // per valid device index); keep the reference member well-formed anyway.
    static std::recursive_mutex fallback;
    return fallback;
}

static ggml::gaudi::shared_launcher_slot * gaudi_device_launch_slot_for_fd(int fd) {
    ggml_backend_gaudi_device_impl * impl = gaudi_device_for_fd(fd);
    return impl != nullptr ? &impl->launch_slot : nullptr;
}

static std::shared_ptr<ggml::gaudi::launcher> gaudi_shared_launcher_for_device(ggml_backend_gaudi_device_impl * impl) {
    if (impl == nullptr) {
        return nullptr;
    }
    // Outer lock held across creation AND publication so the load map and the
    // launcher registry always agree with the slot (the helper re-locks the
    // recursive mutex internally). The load map is a leaf acquired underneath.
    std::lock_guard<std::recursive_mutex> lock(impl->launch_slot.mu);
    std::shared_ptr<ggml::gaudi::launcher> l =
        ggml::gaudi::get_or_create_launcher_locked(impl->launch_slot, [impl]() {
            return std::shared_ptr<ggml::gaudi::launcher>(
                ggml::gaudi::create_launcher(ggml::gaudi::launch_mode::AUTO, impl->fd));
        });
    if (l != nullptr) {
        // The hlthunk launcher registers itself in its constructor; the mock
        // does not, so register here (idempotent) — one launcher, one entry.
        ggml::gaudi::launcher_register(l.get());
        ggml_gaudi_register_load_launcher(impl->fd, l.get());
    }
    return l;
}

static std::shared_ptr<ggml::gaudi::launcher> gaudi_context_make_owned_launcher(int32_t device) {
    if (gaudi_shared_launcher_enabled()) {
        return nullptr;  // shared: the device's launch slot owns the launcher
    }
    // Opt-out (GGML_GAUDI_SHARED_LAUNCHER=0): the historical private launcher,
    // registered in the load map as before (and unregistered in free()).
    const int fd = ggml_gaudi_device_fd(device);
    std::shared_ptr<ggml::gaudi::launcher> l(
        ggml::gaudi::create_launcher(ggml::gaudi::launch_mode::AUTO, fd));
    if (l != nullptr) {
        ggml_gaudi_register_load_launcher(fd, l.get());
    }
    return l;
}

static ggml::gaudi::launcher * gaudi_context_bind_launcher(int32_t device,
                                                           const std::shared_ptr<ggml::gaudi::launcher> & owned) {
    if (owned != nullptr) {
        return owned.get();
    }
    std::shared_ptr<ggml::gaudi::launcher> l =
        gaudi_shared_launcher_for_device(gaudi_device_impl_for_device(device));
    return l.get();  // the device slot keeps the launcher alive
}

static void gaudi_shared_context_add_ref(int32_t device) {
    ggml_backend_gaudi_device_impl * impl = gaudi_device_impl_for_device(device);
    if (impl == nullptr) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(impl->launch_slot.mu);
    impl->launch_slot.active_contexts++;
}

// Called from free() with launch_slot.mu held. The last live context drops the
// shared launcher after draining it (still under the slot mutex, and with all
// contexts' arena claims already released) so a subsequent non-overlapping
// context builds a fresh launcher/arena/L10 table like pre-patch. Overlapping
// contexts (e.g. DFlash target + draft) never drop the count to zero.
static void gaudi_shared_context_release_ref(ggml_backend_gaudi_device_impl * impl, int fd,
                                             ggml::gaudi::launcher * l) {
    if (impl == nullptr || impl->launch_slot.active_contexts == 0) {
        return;
    }
    if (--impl->launch_slot.active_contexts == 0 &&
        l != nullptr && impl->launch_slot.l.get() == l) {
        l->synchronize();
        ggml_gaudi_unregister_load_launcher(fd, l);
        ggml::gaudi::launcher_unregister(l);
        impl->launch_slot.l.reset();
    }
}

// S20 drain under the device's launch-slot mutex (see gaudi-launch.h
// launcher_drain_for_range). A host buffer has fd < 0 and may be touched by
// any device's launcher, so drain under every device slot in index order.
static void gaudi_drain_for_range_locked(int fd, uint64_t addr, uint64_t bytes) {
    if (fd >= 0) {
        ggml_backend_gaudi_device_impl * impl = gaudi_device_for_fd(fd);
        if (impl != nullptr) {
            std::lock_guard<std::recursive_mutex> lock(impl->launch_slot.mu);
            ggml::gaudi::launcher_drain_for_range(addr, bytes);
            return;
        }
        ggml::gaudi::launcher_drain_for_range(addr, bytes);
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_gaudi_reg();
    const size_t       n   = reg != nullptr ? ggml_backend_reg_dev_count(reg) : 0;
    std::vector<std::unique_lock<std::recursive_mutex>> locks;
    locks.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        if (dev != nullptr && dev->context != nullptr) {
            locks.emplace_back(ggml_backend_gaudi_device_impl::from_dev(dev)->launch_slot.mu);
        }
    }
    ggml::gaudi::launcher_drain_for_range(addr, bytes);
}

// Device destructor hook: drop the one shared launcher while the fd and the
// session are still alive. Erases the load-map entry (only if it still points
// at this slot's launcher) and the launcher registry entry, then resets the
// slot; ~hlthunk_launcher drains every pending pass inside reset().
static void gaudi_device_release_shared_launcher(ggml_backend_gaudi_device_impl * impl) {
    if (impl == nullptr) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(impl->launch_slot.mu);
    ggml::gaudi::launcher * l = impl->launch_slot.l.get();
    if (l == nullptr) {
        return;
    }
    ggml_gaudi_unregister_load_launcher(impl->fd, l);
    ggml::gaudi::launcher_unregister(l);
    impl->launch_slot.l.reset();
}

// h1363: free/total device memory for the load hook. Mirrors
// ggml_backend_gaudi_device_impl::get_memory: scal's global_hbm pool when the
// operand shim is up (the default scal-pass route), otherwise the device's
// usable DRAM (the seam-off path has no allocation accounting, exactly as
// get_memory reports it).
static void ggml_gaudi_device_memory(int fd, size_t * free_bytes, size_t * total_bytes) {
    size_t                            free_b  = 0;
    size_t                            total_b = 0;
    ggml_backend_gaudi_device_impl * d      = gaudi_device_for_fd(fd);
    if (d != nullptr) {
        if (d->scal_ops == nullptr || !d->scal_ops->pool_info(&free_b, &total_b)) {
            free_b  = d->memory_total;
            total_b = d->memory_total;
        }
    }
    if (free_bytes != nullptr) {
        *free_bytes = free_b;
    }
    if (total_bytes != nullptr) {
        *total_bytes = total_b;
    }
}

static void gaudi_proc_arena_stats(int * fds, int * chunks) {
    int    nf = 0;
    int    nc = 0;
    auto * r  = ggml_backend_gaudi_reg_context::from_reg(ggml_backend_gaudi_reg());
    if (r != nullptr) {
        for (auto & d : r->devices) {
            if (d == nullptr) {
                continue;
            }
            std::lock_guard<std::mutex> lock(d->repack.mu);
            if (!d->repack.arena.chunks.empty()) {
                ++nf;
                nc += (int) d->repack.arena.chunks.size();
            }
        }
    }
    if (fds != nullptr) {
        *fds = nf;
    }
    if (chunks != nullptr) {
        *chunks = nc;
    }
}

static uint64_t gaudi_proc_arena_chunks(int fd) {
    ggml_backend_gaudi_device_impl * d = gaudi_device_for_fd(fd);
    if (d == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(d->repack.mu);
    return (uint64_t) d->repack.arena.chunks.size();
}

static int gaudi_proc_arena_contexts(int fd) {
    ggml_backend_gaudi_device_impl * d = gaudi_device_for_fd(fd);
    if (d == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(d->repack.mu);
    return d->repack.arena.live_contexts;
}

static uint64_t gaudi_proc_arena_touch(int fd) {
    ggml_backend_gaudi_device_impl * d = gaudi_device_for_fd(fd);
    if (d == nullptr) {
        return 0;
    }
    // no lock held here: gaudi_arena_touch takes the arena lock itself
    return ggml::gaudi::gaudi_arena_touch(d->repack, fd);
}

// h1331: the fault reporter. The card image has no debugger, and the card
// host's apport drops the core of a container process (its executable path
// does not exist on the host), so a host-side crash in a card run left no
// trace. With GGML_GAUDI_FAULT_TRACE=1 the backend prints the signal and
// every frame as <library>+<offset> (offset from the library's load base, so
// the unstripped build tree resolves it), then re-raises with the default
// disposition, so the exit status is the crash's own.
namespace {

void gaudi_fault_report(int sig) {
    void *    frames[64];
    const int n = backtrace(frames, 64);
    fprintf(stderr, "[gaudi-fault] signal %d, %d frames (library+0xoffset symbol):\n", sig, n);
    for (int i = 0; i < n; i++) {
        Dl_info info{};
        if (dladdr(frames[i], &info) != 0 && info.dli_fname != nullptr) {
            fprintf(stderr, "[gaudi-fault] #%d %s+0x%lx %s\n", i, info.dli_fname,
                    (unsigned long) ((uintptr_t) frames[i] - (uintptr_t) info.dli_fbase),
                    info.dli_sname != nullptr ? info.dli_sname : "?");
        } else {
            fprintf(stderr, "[gaudi-fault] #%d %p\n", i, frames[i]);
        }
    }
    fflush(stderr);
    signal(sig, SIG_DFL);
    raise(sig);
}

}  // namespace

// backend registry, called only once for the gaudi backend
ggml_backend_reg_t ggml_backend_gaudi_reg() {
    // h1331: before anything else, so a fault anywhere below is reported
    if (ggml::gaudi::backend_knobs::instance().fault_trace()) {
        std::signal(SIGSEGV, gaudi_fault_report);
        std::signal(SIGBUS, gaudi_fault_report);
                fprintf(stderr, "[gaudi-fault] reporter armed (GGML_GAUDI_FAULT_TRACE=1)\n");
    }
    // h1311: this static may complete its construction AFTER the per-fd session
    // cache (scal_operands::open() builds sessions from the device ctor), so
    // it can be destroyed before that cache. The device dtor therefore releases
    // its session explicitly before scal_destroy/close; see the TEARDOWN ORDER
    // note above session_cache() in gaudi-hlthunk-session.cpp.
    static ggml_backend_gaudi_reg_context registry;

    return &registry.reg;
}

ggml_backend_t ggml_backend_gaudi_init(int32_t device) {
    if (device < 0 || device >= ggml_backend_gaudi_get_device_count()) {
        GGML_LOG_ERROR("%s: error: invalid device %d\n", __func__, device);

        return nullptr;
    }

    ggml_backend_gaudi_context * ctx = new ggml_backend_gaudi_context(device);

    return &ctx->backend;
}

bool ggml_backend_is_gaudi(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_gaudi_guid());
}

int32_t ggml_backend_gaudi_get_device_count() {
    return ggml_gaudi_info().device_count;
}

// Design S test accessors (declared in ggml-gaudi.h). They let the host test
// prove that two contexts on one device share a single launcher and that a
// context free leaves it registered; the unpatched library lacks them, so the
// test resolves them through dlsym and fails cleanly there.
void * ggml_backend_gaudi_test_launcher_ptr(ggml_backend_t backend) {
    if (backend == nullptr || !ggml_backend_is_gaudi(backend)) {
        return nullptr;
    }
    return (void *) ggml_backend_gaudi_context::from_backend(backend)->launcher;
}

size_t ggml_backend_gaudi_test_registered_launcher_count(void) {
    return ggml::gaudi::launcher_registry().size();
}

GGML_BACKEND_DL_IMPL(ggml_backend_gaudi_reg)
