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

// gaudi-launch.h — the launcher interface (design-notes §1). Deliberately
// free of vendor headers: the backend builds launch descriptors, launchers
// execute them. H1 ships the mock (records + optional CPU compute against
// the CI stub's mmap pool); the hlthunk loader (CB packets, kernel ELF
// upload, SOB chains) is the H3 milestone.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// h32: 8 -> 12. A fused delta block (q,k,v, conv state in/out, conv kernel,
// gate/beta raw, recurrent state in/out, output) needs 11 operands, and an
// affine Q4_K gate/up pair needs 11. The hardware descriptor has 16 tensor
// slots (3 are the sync words) and gaudi-cb.cpp emits one TCL write per
// ACTUAL operand, so a larger array changes no existing kernel's image.
#define GAUDI_MAX_TENSORS 12
#define GAUDI_MAX_DIMS    5

namespace ggml::gaudi {

// tensor operand view. dims are logical, FCD (fastest-varying) first — the
// Synapse/TPC convention; trailing dims are 0.
struct gaudi_tensor_view {
    uint64_t device_addr;  // device VA (host pointer under the stub)
    uint32_t dims[GAUDI_MAX_DIMS];
    uint32_t element_size;
    // element strides; all-zero = FCD-derived (dim0 fastest). A non-zero
    // entry overrides that axis — the K5 lanes=rows probe declares the
    // weight as a transposed view {N, K} with strides {K, 1}.
    uint32_t strides[GAUDI_MAX_DIMS];
    // K20: the value the tensor unit returns for lanes past `dims[0]`. 0 is
    // what every shipped descriptor uses (and what the quant kernels' padded
    // weight planes rely on); a probe sets a distinctive pattern to prove the
    // behaviour, and a nonzero value would let a kernel skip its tail stores.
    uint32_t padding_value = 0;  // K20; the default keeps { addr, dims, size, {} } sites clean
};

struct gaudi_launch_desc {
    const char *      kernel_name;                  // e.g. "ggml_add_f32"; resolved by the launcher
    uint32_t          index_space[GAUDI_MAX_DIMS];  // dim0 = instances, 0 = unused
    gaudi_tensor_view tensors[GAUDI_MAX_TENSORS];   // inputs then outputs
    uint32_t          n_inputs;
    uint32_t          n_outputs;
    // K22: a launch may need more partitions than the phase policy would give
    // it -- split-K multiplies the work-item count, so the decode cap (S7b)
    // would leave TPCs idle. 0 = use the policy.
    uint32_t          parts_hint;
};

// N1/S9: completion sync-object address for one partition of a launch.
//
// The TPC adds 1 to the addressed SOB when its descriptor retires. Every
// partition must target a *distinct* SOB: six partitions incrementing one
// shared address is what trips the SM's "calculated SO value
// overflow/underflow" check under sustained load and resets the device
// (h4-oracle-notes §7/§8). The SM is per dcore (a QMAN may only message its
// own dcore's SM), objs_base steps by 0x200000 per dcore and the SO sits at
// +0x6D8; `slot` is the partition's index within its dcore group. The
// message and object strides are both >= 8 B, so slot*8 is a distinct entry
// under either layout.
inline uint32_t gaudi_so_addr(uint32_t dcore, uint32_t slot) {
    return 0xFC1006D8u + (dcore < 4 ? dcore : 0u) * 0x200000u + slot * 8u;
}

class launcher {
  public:
    virtual ~launcher() = default;

    // enqueue; stream-order asynchronous from the caller's perspective
    virtual int launch(const gaudi_launch_desc & d) = 0;

    // block until everything launched so far has drained
    virtual int synchronize() = 0;

    // device fd backing this launcher, or -1 when it has none (the mock).
    // gaudi-ops uses it for one-time weight repacks that need the shim's
    // alloc/copy path (the K5 lanes=rows kernel needs N-fastest weights).
    virtual int device_fd() const { return -1; }

    // true only for a real TPC device: the mock CPU-computes the claimed ops
    // and knows a fixed kernel set, so a dispatch that introduces a new kernel
    // (the K3/K15 cast + wide GEMV) must stay off it. device_fd() is not the
    // discriminator -- the mock returns the fake device's fd.
    virtual bool real_device() const { return false; }

    // launcher-owned device scratch, cached by byte size: intermediate
    // buffers an op needs for one launch (the Q8_1 activation quantizer's
    // x_q/x_d). Launches are synchronous, so reuse across ops is safe, and
    // the launcher owns the fd the allocation must live on — allocating on
    // the ggml allocator instead would make every dispatch grow the graph.
    // Returns the device VA, or 0 when no device is available.
    virtual uint64_t scratch(size_t bytes) {
        (void) bytes;
        return 0;
    }

    // h31 item 0: a buffer that outlives one op, keyed by a caller-chosen slot
    // tag instead of its size. Only the probe uses it (GGML_GAUDI_D6_SLOT=1
    // restores h30's hanging form); the default keeps the plain contract.
    virtual uint64_t scratch_slot(uint32_t slot, size_t bytes) {
        (void) slot;
        return scratch(bytes);
    }

    // h31 item 0 probe: allocate ONE extra launcher buffer of `bytes` and never
    // use it, at the point named by GGML_GAUDI_ALLOC_PROBE. Prices the -nkvo 1
    // trap: is any extra device allocation fatal, or only one made while a pass
    // is in flight? The default does nothing (the mock has no device buffers).
    virtual void probe_alloc(const char * op_name) { (void) op_name; }

    // Pipeline mode (S8/S11-lite): when on, launch() submits without waiting
    // and synchronize() drains everything submitted so far. The backend's
    // graph_compute enables this per graph and synchronizes at the end, so a
    // decode graph pays one wait instead of one per op. Implementations must
    // keep the launched CBs alive until they retire (the hlthunk launcher
    // cycles a ring of SRAM slots). The default is the synchronous contract.
    virtual void set_pipeline(bool on) { (void) on; }

    // True when launch() only *queues* the op (S11 batch mode): the launcher
    // orders dependent ops itself with wait chunks, so a dispatch-time drain
    // between two launches of the same op (K16's quantize -> GEMV) is
    // unnecessary — and would split every MUL_MAT into two passes.
    virtual bool batches() const { return false; }

    // S20 — cross-graph pass overlap. graph_compute() drains at its end in the
    // synchronous contract, so a graph whose work is one pass is
    // build -> stage -> submit -> wait with nothing to overlap. The 27B's
    // decode is exactly that (median 1 pass per graph_compute, ~430 graphs a
    // token, 24 % of the token outside graph_compute), so every microsecond of
    // host work is exposed twice over: the pass's own build/stage/submit, and
    // the host-side splits and copies that run between two graphs.
    //
    // end_graph() closes the graph's last pass *without* draining it, so the
    // host runs the next graph's splits (CPU ops included) while the device
    // executes this one. `synchronize()` keeps its contract — the scheduler
    // calls it exactly when it is about to touch a buffer on the host.
    virtual int end_graph() { return synchronize(); }

    // Does a pass that has been submitted but not yet drained still read or
    // write any byte of [addr, addr + bytes)? A host-mediated access to that
    // range must drain first (launcher_drain_for_range below); anything else
    // may proceed while the pass is in flight.
    virtual bool inflight_touches(uint64_t addr, uint64_t bytes) const {
        (void) addr;
        (void) bytes;
        return false;
    }

    // h34 item 0: read a raw device VA back to the host (the D4 self-check
    // compares the fused launch against the two single-op launches on the
    // same operands, and the scratch outputs have no ggml_tensor to read).
    virtual bool read_bytes(uint64_t va, void * host, size_t n) {
        (void) va; (void) host; (void) n;
        return false;
    }

    // mock: dump recorded launches for debugging
    virtual void debug_dump() {}
};

// S20: the buffer vtable carries no backend pointer (set_tensor/get_tensor are
// static methods over an opaque buffer context), so a host access to a device
// or host-buft range asks the registry which launchers have work in flight.
// Copies between splits are the one host operation that can race a deferred
// pass; everything else the host does between graphs is CPU-only.
//
// Single-threaded by construction: launches, drains and the copies between them
// all come from the calling thread (the ggml scheduler's), and the backend opens
// one device per process.
inline std::vector<launcher *> & launcher_registry() {
    static std::vector<launcher *> registry;
    return registry;
}

inline void launcher_register(launcher * l) {
    if (l == nullptr) {
        return;
    }
    auto & r = launcher_registry();
    if (std::find(r.begin(), r.end(), l) == r.end()) {
        r.push_back(l);
    }
}

inline void launcher_unregister(launcher * l) {
    auto & r = launcher_registry();
    r.erase(std::remove(r.begin(), r.end(), l), r.end());
}

// Drain every registered launcher whose in-flight pass touches the range.
// Returns the number of drains performed (0 = nothing was at risk).
inline size_t launcher_drain_for_range(uint64_t addr, uint64_t bytes) {
    size_t drained = 0;
    for (launcher * l : launcher_registry()) {
        if (l->inflight_touches(addr, bytes)) {
            l->synchronize();
            drained++;
        }
    }
    return drained;
}

enum class launch_mode {
    MOCK,
    IMPERATIVE,
    GRAPH,
    HLTHUNK,
    BRIDGE,
    AUTO,
};

// Create the launcher selected by $GGML_GAUDI_LAUNCH (design-notes §8).
// AUTO resolves the env var ("mock" | "hlthunk"); HLTHUNK builds the real
// loader (H3 A6) and falls back to the mock when no usable device exists.
// The caller owns the returned launcher.
// `fd` (optional): the device fd the backend already owns. The driver allows a
// single hlthunk_open per device per process, so the launcher must share it
// via gaudi_session_for_fd instead of opening its own (two-opens test: fd1 ok,
// fd2 = -1 on this driver). -1 keeps the standalone behaviour (tests, rungs).
launcher * create_launcher(launch_mode mode = launch_mode::AUTO, int fd = -1);

// real hlthunk loader impl (gaudi-launch-hlthunk.cpp, GNU/Clang only) —
// opens its own device fd + session, uploads kernel ELFs, submits the §6.4
// launch CB per op. Returns nullptr when no usable device: callers fall back
// to the mock launcher.
launcher * create_hlthunk_launcher(int fd = -1);

}  // namespace ggml::gaudi
