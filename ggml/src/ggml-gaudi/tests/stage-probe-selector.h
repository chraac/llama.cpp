// h1265: the stage-probe body selector, as one shared predicate.
//
// The staged load-rate ELFs (stage0..7/9/10_blk128) and the 256-row half body
// (gemv_q4_0_blk128half) were RETIRED at h1265 together with their sources. The
// stage_probe rung now accepts only the two shipped-body drop-ins (shuf, bias)
// and the xdrow lane-order witness (h1237 item 1); every other value -- the old
// "stage"/"0" default, "half", and any staged number -- is refused.
//
// This header is the single source of that accepted-spelling set so the host
// test (test-gaudi-stage-selector.cpp) pins the REAL predicate used by
// gaudi-bringup.cpp's rung_stage_probe(), rather than a re-implementation.
#pragma once

#include <cstring>

namespace gaudi_stage_probe {

enum class Body {
    Invalid,   // refused: retired arms, empty, or an unknown spelling
    Shuf,      // gemv_q4_0_blk128shuf_xr (the reader-only shipped body)
    Bias,      // gemv_q4_0_blk128bias_xr (the fused GEMV+ADD reader-only body)
    Xdrow,     // xdrow_blk128 (the h1237 item 1 lane-order witness)
    Vlm,       // vlm_size_probe (h1348 Item 1: the vector local memory size probe)
    Xp,        // gemv_q4_0_blk128shuf_xp on the rung's own stuffed plane (h1348 baseline)
    Chain,     // quantize_q8_1_pack_xp, then gemv_q4_0_blk128shuf_xp, on one f32 activation (h1348)
    Fq,        // gemv_q4_0_blk128shuf_xp_fq, the fused body, on the same activation (h1348)
    Fqd,       // gemv_q4_0_blk128shuf_xp_fqd, the fused body writing its plane back (h1349 Item 1)
    Fs,        // gemv_q4_0_blk128shuf_xp_fs, the fused body with its plane in a scratch tensor (h1350)
    Fr,        // gemv_q4_0_blk128shuf_xp_fr, the same with pass 1 hand-pipelined (h1352)
    Xp256,     // gemv_q4_0_blk128shuf_xp_r256, the xp body at 256 rows per item (h1362)
    Xp128,     // gemv_q4_0_blk128shuf_xp_r128, the xp body at 128 rows per item (h1362)
    Xp256Noshuf,  // gemv_q4_0_blk128shuf_xp_r256_noshuf, the 256-row body without its operand shuffles (h1362)
    Xp256Noact,   // gemv_q4_0_blk128shuf_xp_r256_noact, the 256-row body without its shuffles and activation loads (h1362)
    Xp256NoactC0x2,  // gemv_q4_0_blk128shuf_xp_r256_noact_c0x2, the noact ablation with c0 unrolled by 2 (h1362)
    Xp256NoactBx2,   // gemv_q4_0_blk128shuf_xp_r256_noact_bx2, the noact ablation with b unrolled by 2 (h1362)
    Xp256C0x2,       // gemv_q4_0_blk128shuf_xp_r256_c0x2, the exact 256-row body with c0 unrolled by 2 (h1362)
    Bias256C0x2,     // gemv_q4_0_blk128bias_xr_r256_c0x2, the fused residual body at 256 rows with c0 unrolled by 2 (phase4 item A)
    Xp768C0x2,       // gemv_q4_0_blk128shuf_xp_r768_c0x2, the exact 768-row (3 looped 256-row pairs) xp body (phase4 item B)
};

// Parse GAUDI_STAGE_BODY. Empty/null is refused: the old "empty == stage 0"
// default arm is gone with the staged ELFs. "stage", "half" and stage numbers
// are refused by design (the retired arms).
inline Body parse(const char * s) {
    if (s == nullptr || s[0] == '\0') {
        return Body::Invalid;
    }
    if (std::strcmp(s, "shuf")  == 0) { return Body::Shuf;  }
    if (std::strcmp(s, "bias")  == 0) { return Body::Bias;  }
    if (std::strcmp(s, "xdrow") == 0) { return Body::Xdrow; }
    if (std::strcmp(s, "vlm")   == 0) { return Body::Vlm;   }
    if (std::strcmp(s, "xp")    == 0) { return Body::Xp;    }
    if (std::strcmp(s, "chain") == 0) { return Body::Chain; }
    if (std::strcmp(s, "fq")    == 0) { return Body::Fq;    }
    if (std::strcmp(s, "fqd")   == 0) { return Body::Fqd;   }
    if (std::strcmp(s, "fs")    == 0) { return Body::Fs;    }
    if (std::strcmp(s, "fr")    == 0) { return Body::Fr;    }
    if (std::strcmp(s, "xp256") == 0) { return Body::Xp256; }
    if (std::strcmp(s, "xp128") == 0) { return Body::Xp128; }
    if (std::strcmp(s, "xp256noshuf") == 0) { return Body::Xp256Noshuf; }
    if (std::strcmp(s, "xp256noact") == 0) { return Body::Xp256Noact; }
    if (std::strcmp(s, "xp256noactc0x2") == 0) { return Body::Xp256NoactC0x2; }
    if (std::strcmp(s, "xp256noactbx2") == 0) { return Body::Xp256NoactBx2; }
    if (std::strcmp(s, "xp256c0x2") == 0) { return Body::Xp256C0x2; }
    if (std::strcmp(s, "bias256c0x2") == 0) { return Body::Bias256C0x2; }
    if (std::strcmp(s, "xp768c0x2") == 0) { return Body::Xp768C0x2; }
    return Body::Invalid;   // "stage", "half", "0", "5", ...: retired at h1265
}

// The "real" bodies run on the stage-4 / production planes and store the
// body's f32 output; xdrow is the small lane-order witness (its own output).
inline bool is_real(Body b) { return b == Body::Shuf || b == Body::Bias || b == Body::Bias256C0x2; }

}  // namespace gaudi_stage_probe
