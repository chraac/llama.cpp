// mme_epilogue_widen_bf16_gaudi2.c -- h1402 Item 2 test probe: plain C bf16
// -> f32 dst widen on the MME C layout (C [N, M], N contiguous dim0).
#define MME_EPI_SRC   0
#define MME_EPI_SCALE 0
#include "kernels/tests/mme_epilogue_probe.h"
