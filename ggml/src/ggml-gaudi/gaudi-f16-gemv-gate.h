#pragma once

// gaudi-f16-gemv-gate.h — Step 3: the pure shape gate for the dense F16
// narrow (f32 activation -> f16 weights) decode GEMV body
// (GGML_GAUDI_F16_GEMV_BODY=auto, default; reached with GGML_GAUDI_WIDE_ACT=0).
//
// Step 2 cells (default partitions, median us/op, old f16 -> f16_r2):
//   2048x8192   220.45 -> 132.00 (-40.1 %)   r2
//   256x8192     54.21 ->  45.20 (-16.6 %)   r2
//   2048x512     40.28 ->  34.36 (-14.7 %)   r2
//
// Rule: n == 1 keeps the old one-row f16 body; every measured n >= 2 shape is
// sent to r2 and is faster. Named force values (f16 / f16_r2) bypass it.

#include <cstdint>

namespace ggml::gaudi {

struct f16_gemv_choice {
    const char * kernel;
    uint32_t     rows;
};

static inline f16_gemv_choice f16_gemv_gate(uint32_t k, uint32_t n) {
    (void) k;
    if (n < 2u) {
        return { "ggml_gemv_f16", 1u };
    }
    return { "ggml_gemv_f16_r2", 2u };
}

}  // namespace ggml::gaudi
