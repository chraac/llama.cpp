#pragma once

// gaudi-bf16-gemv-gate.h — the pure shape gate for the dense BF16 decode
// GEMV body (GGML_GAUDI_BF16_GEMV_BODY=auto, default).
//
// The one-row wide-activation body gemv_bf16a_gaudi2.c was removed at the
// user's decision; git history at 387b841da9 keeps it as the h1422 A/B
// control. The gate now picks between the two rows-per-item bodies:
//
//   shape       rule             cell evidence (h1422 p16, us/op)
//   8192x4      n < 32    r2      r2 26.6 vs bf16a 26.4 (tie; r6 29.0 loses)
//   256x8192    k <=256   r2      53.4 -> 46.5 (-12.9 %; r6 60.7 loses)
//   512x2048    otherwise r6      r6 39.1 vs bf16a 38.0 (+2.9 %, the only
//                                 measured loss; 40 ops per token)
//   default               r6      2048x32   31.4 -> 25.7
//                                2048x128  32.9 -> 28.9
//                                2048x512  41.3 -> 33.2
//                                2048x2048 78.9 -> 43.2
//                                2048x4096 128.0 -> 54.4
//                                4096x2048 86.8 -> 48.9
//                                8192x256  43.9 -> 39.4
//                                2048x8192 225.3 -> 77.7
//
// Rule: k <= 256 or n < 32 takes r2 (the 8192x4 tie and the 256x8192 win);
// everything else takes r6, paying +2.9 % at 512x2048 (the only measured
// loss, 40 ops per token).
// The knob's explicit force values (bf16a_r2 / bf16a_r6) bypass this gate.

#include <cstdint>

namespace ggml::gaudi {

struct bf16_gemv_choice {
    const char * kernel;  // dispatch name the loader resolves to <base>_gaudi2.o
    uint32_t     rows;    // rows per work item (index space ceil(N / rows))
};

static inline bf16_gemv_choice bf16_gemv_gate(uint32_t k, uint32_t n) {
    if (k <= 256u || n < 32u) {
        return { "ggml_gemv_bf16a_r2", 2u };
    }
    return { "ggml_gemv_bf16a_r6", 6u };
}

}  // namespace ggml::gaudi
