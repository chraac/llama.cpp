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

// gaudi-host-map.h — P1a: host memory the TPCs can read.
//
// A TPC only sees memory that is in the device MMU. `hlthunk_host_memory_map`
// pins a host range into that MMU and returns a device VA; descriptors must
// carry the VA, while `ggml_tensor::data` must keep the host pointer (llama.cpp
// and the CPU backend dereference it). This registry maps each host buffer
// once and translates views inside it by offset.
//
// It deliberately accepts *any* host pointer, not just our own host buffer
// type: with `-nkvo 1` the KV cache is allocated with
// `ggml_backend_cpu_buffer_type()` (src/llama-kv-cache.cpp), so it is neither
// our host buft nor our device buft. Foreign mappings live until the fd closes
// (we do not own those buffers); our own host buffers are unmapped at free.

#pragma once

#include <cstddef>
#include <cstdint>

namespace ggml::gaudi {

// Map [ptr, ptr + size) on `fd`, or return the VA of a covering range already
// mapped. Returns the device VA for `ptr`, or 0 on failure.
// `owner` is the ggml_backend_buffer the range belongs to. It is only an
// identity: a buffer freed and reallocated at the same host address must not
// inherit the old mapping (the old VA covers the old size, which may be
// smaller — the device would read past the mapped pages), so a lookup whose
// owner differs re-maps and drops the stale entry.
uint64_t gaudi_host_map(int fd, const void * ptr, size_t size, const void * owner);

// Device VA for [ptr, ptr + size) inside a range mapped for `owner`, or 0 when
// it is not mapped (or not covered). This is the descriptor-path lookup: it
// never performs an ioctl.
uint64_t gaudi_host_va(const void * ptr, size_t size, const void * owner);

// Drop the mapping whose base is `ptr` (buffer free). No-op when unmapped.
void gaudi_host_unmap(const void * ptr);

// Drop every mapping (tests, fd teardown). Unmaps before forgetting.
void gaudi_host_map_clear();

// Number of live mappings and the bytes they pin (tests/diagnostics).
size_t   gaudi_host_map_count();
uint64_t gaudi_host_map_bytes();

}  // namespace ggml::gaudi
