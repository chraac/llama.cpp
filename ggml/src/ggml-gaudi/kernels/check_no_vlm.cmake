# check_no_vlm.cmake — fails the build if the flash-attention kernel spills to
# VLM (Vector Local Memory).
#
# Why this is a build gate and not a test: a VLM spill in the wide FA body is
# invisible to every hardware-free check we have. The sim and the mock compute
# from the same descriptors and the same bytes and agree with the reference; the
# kernel is exact in isolation on the card too. The defect only appears after a
# large op sweep, when VLM still holds a previous kernel's spill and the
# compiler's `st_l_v` is scheduled one bundle after the `ld_tnsr` that fills it
# (2026-10-31: 2-6 % NMSE in the first head of every 256-wide launch). The only
# local signal is the disassembly, so that is what is checked.
#
# Invoked by kernels/CMakeLists.txt with -DASM=<flash_attn..._gaudi2.tpcasm>.

if (NOT DEFINED ASM OR NOT EXISTS "${ASM}")
    message(FATAL_ERROR "check_no_vlm: no disassembly at '${ASM}'")
endif()

# The gate is generic; callers pass a kernel-specific message.
if (NOT DEFINED KERNEL)
    set(KERNEL "flash_attn_ext_f32_gaudi2")
endif()
if (NOT DEFINED WHY)
    set(WHY "this breaks head_dim 256 on the card after any large op sweep (first head of each launch computes from a stale slot; sim, mock and isolated runs all pass). Keep every value in a register: see FA_BODY_NV4 in flash_attn_ext_f32_gaudi2.c and the h14 handover.")
endif()

file(READ "${ASM}" _asm)

string(REGEX MATCHALL "(st_l_v|ld_l_v)[ \t]+[^;]*" _vlm "${_asm}")
if (_vlm)
    string(REPLACE ";" "\n    " _vlm "${_vlm}")
    message(FATAL_ERROR
        "${KERNEL} spills to VLM — ${WHY}\n"
        "  offending instructions:\n"
        "    ${_vlm}")
endif()
