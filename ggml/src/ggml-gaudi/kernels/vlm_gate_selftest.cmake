# vlm_gate_selftest.cmake — proves check_no_vlm.cmake can fail.
#
# h87: a gate that is wired but never bites is not a gate. This script runs
# check_no_vlm.cmake twice on the same synthetic dump. The dump follows the
# real .tpcasm formatting (each instruction ends with ';', which is what
# check_no_vlm.cmake's `[^;]*` tail relies on) and carries exactly one st_l_v
# and one ld_l_v, i.e. the measured count is 2.
#   positive arm: ALLOW_VLM=2 (the measured count) -> must pass
#   negative arm: ALLOW_VLM=1 (count - 1)          -> must fail
# Registered as ctest `vlm_gate_selftest` by kernels/CMakeLists.txt; also
# runnable directly:
#   cmake -DCHECK=<...>/check_no_vlm.cmake -DWORK=<writable dir> -P vlm_gate_selftest.cmake

if (NOT DEFINED CHECK OR NOT EXISTS "${CHECK}")
    message(FATAL_ERROR "vlm_gate_selftest: pass -DCHECK=<path to check_no_vlm.cmake>")
endif()
if (NOT DEFINED WORK)
    message(FATAL_ERROR "vlm_gate_selftest: pass -DWORK=<writable dir for the synthetic dump>")
endif()

file(MAKE_DIRECTORY "${WORK}")
set(_dump "${WORK}/vlm_gate_selftest_dump.tpcasm")
file(WRITE "${_dump}" "  st_l_v  v0, 0;\n  ld_l_v  v0, 0;\n")

execute_process(
    COMMAND ${CMAKE_COMMAND} "-DASM=${_dump}" -DKERNEL=vlm_gate_selftest
            -DALLOW_VLM=2 "-DWHY=positive arm: the measured count must pass"
            -P "${CHECK}"
    RESULT_VARIABLE _pos_rc
    OUTPUT_VARIABLE _pos_out
    ERROR_VARIABLE _pos_err)
if (NOT _pos_rc EQUAL 0)
    message(FATAL_ERROR "vlm_gate_selftest: positive arm (ALLOW_VLM=2, count=2) FAILED:\n${_pos_out}${_pos_err}")
endif()

execute_process(
    COMMAND ${CMAKE_COMMAND} "-DASM=${_dump}" -DKERNEL=vlm_gate_selftest
            -DALLOW_VLM=1 "-DWHY=negative arm: count-1 must fail"
            -P "${CHECK}"
    RESULT_VARIABLE _neg_rc
    OUTPUT_VARIABLE _neg_out
    ERROR_VARIABLE _neg_err)
if (_neg_rc EQUAL 0)
    message(FATAL_ERROR "vlm_gate_selftest: negative arm (ALLOW_VLM=1, count=2) PASSED -- the gate does not bite")
endif()

message(STATUS "vlm_gate_selftest: OK -- positive arm passed (2 <= 2), negative arm failed as required (2 > 1)")
