#pragma once

// gaudi-bf16-gemv-gate.h — h1422 Item 3b: the pure shape gate for the dense
// BF16 decode GEMV body (GGML_GAUDI_BF16_GEMV_BODY=auto, default).
//
// The rule is a small table read off the p16 card cells (median wall us/op,
// baseline -> chosen), not off the load model:
//
//   shape       rule            cell evidence (p16)
//   8192x4      n < 32  bf16a   26.4; r4 25.8 tie, r2 26.6, r6 29.0 (+9.8 %)
//   256x8192    k <=256 r2      53.4 -> 46.5 (-12.9 %); r4 76.9, r6 60.7 lose
//   512x2048    k <=512 bf16a   38.0; r2 52.9, r4 41.2, r6 39.1 all lose
//   default              r6     2048x32   31.4 -> 25.7
//                               2048x128  32.9 -> 28.9
//                               2048x512  41.3 -> 33.2
//                               2048x2048 78.9 -> 43.2
//                               2048x4096 128.0 -> 54.4
//                               4096x2048 86.8 -> 48.9
//                               8192x256  43.9 -> 39.4
//                               2048x8192 225.3 -> 77.7
//
// Unmeasured shapes take the conservative arm of the nearest measured axis:
// n < 32 and k <= 512 keep the shipped bf16a body; everything else is r6.
// The knob's explicit force values (bf16a / bf16a_r2 / bf16a_r4 / bf16a_r6,
// plus the registered r2g/r4g/k2 probe bodies) bypass this gate.

#include <cstdint>

namespace ggml::gaudi {

struct bf16_gemv_choice {
    const char * kernel;  // dispatch name the loader resolves to <base>_gaudi2.o
    uint32_t     rows;    // rows per work item (index space ceil(N / rows))
};

static inline bf16_gemv_choice bf16_gemv_gate(uint32_t k, uint32_t n) {
    if (n < 32u) {
        return { "ggml_gemv_bf16a", 1u };
    }
    if (k <= 256u) {
        return { "ggml_gemv_bf16a_r2", 2u };
    }
    if (k <= 512u) {
        return { "ggml_gemv_bf16a", 1u };
    }
    return { "ggml_gemv_bf16a_r6", 6u };
}

}  // namespace ggml::gaudi
