// mme_epilogue_scale_bf16_gaudi2.c -- h1402 Item 2 test probe: C bf16 ->
// f32 dst with per-output-channel w_scale[n] and scalar x_scale.
#define MME_EPI_SRC   0
#define MME_EPI_SCALE 1
#include "kernels/tests/mme_epilogue_probe.h"
