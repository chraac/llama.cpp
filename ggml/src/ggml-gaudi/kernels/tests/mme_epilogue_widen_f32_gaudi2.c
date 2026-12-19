// mme_epilogue_widen_f32_gaudi2.c -- h1402 Item 2 test probe: plain C f32
// -> f32 dst store on the MME C layout (C [N, M], N contiguous dim0).
#define MME_EPI_SRC   1
#define MME_EPI_SCALE 0
#include "kernels/tests/mme_epilogue_probe.h"
