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

// gaudi-ops.h — ggml op → launcher descriptor dispatch. H1: ADD (f32), the
// first rung of the ladder; MUL_MAT GEMV and friends follow with real kernels.

#pragma once

#include "gaudi-launch.h"
#include "ggml.h"

// Build a launch descriptor for dst's op and enqueue it on the launcher.
// Returns false when the op is not implemented.
bool ggml_gaudi_compute_forward(ggml::gaudi::launcher & l, struct ggml_tensor * dst);

// K5 weight repack cache (gaudi-ops.cpp): the lanes=rows GEMV needs the
// weights N-fastest, so the first GEMV on a tensor allocates a transposed
// device copy. These drop it when the tensor is rewritten or its buffer dies.
void gaudi_gemv_repack_forget(const struct ggml_tensor * t);
void gaudi_gemv_repack_drop_range(uint64_t lo, uint64_t hi);

namespace ggml::gaudi {
// create-or-get the N-fastest device copy of a GEMV weight (0 on failure)
uint64_t gaudi_gemv_repack(int fd, const struct ggml_tensor * w);
}
