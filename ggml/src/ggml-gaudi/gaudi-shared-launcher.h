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

// gaudi-shared-launcher.h — Design S: ONE launcher per device, shared by every
// backend context on that device.
//
// Root cause of the multi-context crash (DFlash2: target + draft llama_context
// on the same device): each ggml_backend_gaudi_context used to construct its
// own hlthunk_launcher. Both launchers share the device fd and therefore the
// same SRAM CB virtual addresses (arena base + offset, batch pass SRAM), the
// same hard-coded SOB slots / MME SOBs and SM monitor ids, while each keeps
// private arenas, L10 pass caches and SO-slot bookkeeping. A deferred compute
// stream (S20: end_graph() leaves the last pass in flight) from context A
// could therefore execute over CB bytes / SO objects clobbered by context B.
//
// Sharing one launcher per device under one mutex reuses the single-launcher
// machinery the launcher already implements for sequential graphs: append-only
// arena + suffix upload, batch_wait_inflight() before a pass store, L10
// VA-exact and content-verified keys, and arena_reset waiting for everything.
// Every entry point that drives the launcher (graph_compute, synchronize, the
// buffer drain / materialise hooks and the load hook) takes the same slot
// mutex; it is recursive because buffer callbacks and nested synchronize()
// calls re-enter from inside graph_compute on the same thread.

#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>

#include "gaudi-launch.h"

namespace ggml {
namespace gaudi {

// One shared-launcher slot per device (owned by ggml_backend_gaudi_device_impl).
// `mu` serializes every launcher access on the device; `l` is the single
// launcher instance shared by all overlapping contexts on the device. It is
// released when `active_contexts` drops back to 0 (so a later sequential,
// non-overlapping context starts from a fresh arena and L10 table, matching
// per-context launchers) and again in the device destructor as a backstop.
struct shared_launcher_slot {
    std::recursive_mutex      mu;
    std::shared_ptr<launcher> l;
    size_t                    active_contexts = 0;
};

// Create the slot's launcher on the first call and return it thereafter. The
// factory runs under the slot mutex, so concurrent first callers construct
// exactly one launcher and all receive the same shared_ptr.
template <typename Factory>
std::shared_ptr<launcher> get_or_create_launcher_locked(shared_launcher_slot & slot, Factory && make) {
    std::lock_guard<std::recursive_mutex> lock(slot.mu);
    if (!slot.l) {
        slot.l = make();
    }
    return slot.l;
}

}  // namespace gaudi
}  // namespace ggml
