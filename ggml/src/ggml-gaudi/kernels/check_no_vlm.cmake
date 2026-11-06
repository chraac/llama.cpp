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

# ALLOW_VLM (default 0): an explicit, recorded exception. The count is every
# VLM instruction in the dump — `st_l_v` AND `ld_l_v`, so a body measured as
# "11 st_l_v" is 22 VLM instructions when the matching loads are counted.
# A caller that ships a body whose spill was measured and accepted passes the
# exact count; the gate then fails only if the spill GROWS, so the exception
# cannot silently become a regression. Set by kernels/CMakeLists.txt's `4_2`
# pair for the h76 q6_K prefill tile (2816 B / 11 st_l_v + 11 ld_l_v, fewer
# than every other shipped 4-column default) after the owner approved the
# promotion on 2026-11-06.
if (NOT DEFINED ALLOW_VLM)
    set(ALLOW_VLM 0)
endif()

file(READ "${ASM}" _asm)

string(REGEX MATCHALL "(st_l_v|ld_l_v)[ \t]+[^;]*" _vlm "${_asm}")
list(LENGTH _vlm _n_vlm)
if (_n_vlm GREATER ALLOW_VLM)
    string(REPLACE ";" "\n    " _vlm "${_vlm}")
    message(FATAL_ERROR
        "${KERNEL} spills to VLM (${_n_vlm} instructions, ${ALLOW_VLM} allowed) — ${WHY}\n"
        "  offending instructions:\n"
        "    ${_vlm}")
elseif (_n_vlm GREATER 0)
    message(STATUS "${KERNEL}: ${_n_vlm} VLM instructions within the recorded allowance of ${ALLOW_VLM} — ${WHY}")
endif()
