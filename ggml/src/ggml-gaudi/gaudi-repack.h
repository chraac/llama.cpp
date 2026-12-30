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

// gaudi-repack.h — internals of gaudi-repack.cpp that gaudi-ops.cpp still
// calls. The public repack API lives in gaudi-ops.h; this header exists only
// because two pieces of the plane machinery are shared with the non-repack
// immutable-plane helpers that stayed in gaudi-ops.cpp.

#pragma once

#include "gaudi-ops.h"

namespace ggml::gaudi {

// device allocation + mapping for a repack copy, sub-allocated from the
// device's bump arena; empty on failure. Caller holds ar.mu.
// h1335 Item 3: `reserve` leases extra bytes in the same chunk (for a plane
// bumped right after this one); `place` requests a new chunk whose start sits
// kRepackPlacePhase into the kRepackPlacePeriod cycle (gated by the arena's
// knob flag and the seam; defaults keep the old bump path byte for byte).
repack_alloc repack_alloc_device(gaudi_arena & ar, int fd, size_t bytes, size_t reserve = 0,
                                 bool place = false);

// h133: the f16 N-fastest repack for the token-tile prefill GEMM, materialised
// on first use (0 on failure — the caller falls back to the CPU path).
uint64_t f16_repack_ensure(gaudi_arena & ar, int fd, const struct ggml_tensor * w);

// h266: the decode MUL_MAT's block-128 weight plane (a second plane for the
// same tensor). n_pad is a 512-row multiple.
bool gaudi_q4_0_blk128_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                              uint64_t & w_d, uint32_t & n_pad);

// h266/h269/h270/h271: the packed activation plane the blk128 body reads; 0
// falls back to the natural plane and the shipped body.
uint64_t gaudi_q4_0_blk128_plane(gaudi_dispatch_state & state, int fd, uint32_t k, uint32_t n_tok,
                                 const struct ggml_tensor * act);

// L10: plane creations/releases so far (the prepared-pass cache's side-effect
// check and invalidation stamp).
uint64_t gaudi_repack_generation();

// h1479 L3: stamp a plane creation that did not come through the weight
// repack helpers (the decode conv-update weight plane), so the L10
// prepared-pass cache does not store the pass that built it; mirrors the
// counter bump the repack paths do on `repack_generation_v++`.
void gaudi_repack_note_plane();

}  // namespace ggml::gaudi
