#pragma once

// gaudi-f32-gemv-gate.h — Step 3: the pure shape gate for the dense F32
// decode GEMV body (GGML_GAUDI_F32_GEMV_BODY=auto, default).
//
// Evidence from the Step 2 cells (default partitions, median us/op):
//   shape       old f32   r2      r4      r6        rule
//   2048x256    34.50     31.97   27.47   25.46     r6 (-26.2 %; MoE router)
//   2048x1      14.07     15.72   15.96   16.55     old  (row bodies +11..18 %)
//   2048x512    40.24     35.38   29.36   26.78     r6 (-33.4 %)
//   2048x4096   131.42    88.35   62.19   53.98     r6 (-58.9 %)
//   8192x256    41.62     36.55   31.67   30.02     r6 (-27.9 %)
//   256x8192    56.60     124.80  73.31   55.18     r6 (-2.5 %; r2/r4 lose)
//   2048x32     28.20     28.14   20.97   19.57     r6 (-30.6 %)
//
// Rule: n == 1 keeps the old one-row gemv_f32 body (every row body is >2 %
// slower there); everything else takes r6, which is faster on every measured
// n >= 2 shape and clears the router bar (25.46 vs 34.50 = -26.2 %).
// The knob's explicit force values (f32 / f32_r2 / f32_r4 / f32_r6) bypass
// this gate.

#include <cstdint>

namespace ggml::gaudi {

struct f32_gemv_choice {
    const char * kernel;
    uint32_t     rows;
};

static inline f32_gemv_choice f32_gemv_gate(uint32_t k, uint32_t n) {
    (void) k;
    if (n < 2u) {
        return { "ggml_gemv_f32", 1u };
    }
    return { "ggml_gemv_f32_r6", 6u };
}

}  // namespace ggml::gaudi
