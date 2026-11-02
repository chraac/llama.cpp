# check_no_lut_overflow.cmake -- fail the build if a kernel's TPC compile asked
# for more special-function tables than the LUT cache holds.
#
#   cmake -DLOG=<compile log> -DKERNEL=<name> [-DWHY=<text>] -P check_no_lut_overflow.cmake
#
# Why a gate and not a test: the overflow is SIM-INVISIBLE. tpc-clang prints
# "number of requested special function IDs exceeds LUT cache capacity" and
# then emits a kernel whose LUT lookups miss for some inputs; the simulator
# models the lookup as exact and the card returns garbage only for those lanes
# (h38: gdn_block_f32's in-kernel sigmoid+exp+log+rsqrt -- 240/240 mismatched
# on the card with the sim green 6/6). It is the LUT analogue of the VLM spill
# trap that check_no_vlm.cmake guards.
#
# Reference point: gated_delta_net_f32, card-proven, asks for rsqrt+exp and does
# not warn. A kernel that needs sigmoid/softplus/exp/log/rsqrt together is
# already over budget -- move the gates out to the ops the backend claims.

if(NOT DEFINED LOG)
    message(FATAL_ERROR "check_no_lut_overflow: LOG is not set")
endif()
if(NOT EXISTS "${LOG}")
    message(FATAL_ERROR "check_no_lut_overflow: compile log '${LOG}' does not exist")
endif()

file(READ "${LOG}" _out)

string(FIND "${_out}" "exceeds LUT cache capacity" _pos)
if(NOT _pos EQUAL -1)
    file(STRINGS "${LOG}" _lines REGEX "exceeds LUT cache capacity")
    string(REPLACE ";" "\n  " _lines "${_lines}")
    message(FATAL_ERROR
        "${KERNEL}: TPC LUT-cache overflow -- this kernel is not shippable.\n"
        "  ${_lines}\n"
        "  Why: ${WHY}\n"
        "  The simulator and the card run do not show it; the lookup misses "
        "silently on some inputs.\n"
        "  Fix: reduce the kernel's special-function set (rsqrt/exp/log/"
        "sigmoid/tanh share the LUT cache).")
endif()
