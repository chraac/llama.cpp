# check_spill_counts.cmake — gate tpc-clang's own -spill-count report (h90/T13).
#
# Why this exists: a VLM spill is invisible to the simulator and the mock, and
# check_no_vlm.cmake only sees the instructions that survived into .tpcasm. The
# compiler already reports the whole register picture; this gate reads it and
# fails on anything above the recorded budget, including a spill the scheduler
# eliminated but the register allocator still paid for.
#
# Invoked as:
#   cmake -DBUILD_DIR=<kernel build dir> -DBUDGETS=<spill_budgets.cmake> \
#         [-DSELFTEST=1] -P check_spill_counts.cmake
#
# SELFTEST=1 runs every budget at one below its recorded value and requires the
# gate to reject; the normal form must accept. That is the h87 self-test pattern
# (a gate that is added but unreachable is not a gate).

if (NOT DEFINED BUILD_DIR)
    message(FATAL_ERROR "check_spill_counts: BUILD_DIR is not set")
endif()
if (NOT DEFINED BUDGETS)
    set(BUDGETS "${CMAKE_CURRENT_LIST_DIR}/spill_budgets.cmake")
endif()
if (NOT EXISTS "${BUDGETS}")
    message(FATAL_ERROR "check_spill_counts: no budget file at '${BUDGETS}'")
endif()
include(${BUDGETS})

# ---- budget map -------------------------------------------------------------
set(_MAP)
foreach (_row IN LISTS SPILL_BUDGETS)
    string(REGEX REPLACE "[ \t]+" ";" _f "${_row}")
    list(LENGTH _f _n)
    if (NOT _n EQUAL 4)
        message(FATAL_ERROR "check_spill_counts: bad budget row '${_row}'")
    endif()
    list(GET _f 0 _o)
    list(GET _f 1 _v)
    list(GET _f 2 _a)
    list(GET _f 3 _b)
    list(FIND _MAP "${_o}" _dup)
    if (NOT _dup EQUAL -1)
        message(FATAL_ERROR "check_spill_counts: duplicate budget for '${_o}'")
    endif()
    list(APPEND _MAP "${_o}")
    set(_BUD_${_o}_VRF "${_v}")
    set(_BUD_${_o}_VLM "${_a}")
    set(_BUD_${_o}_SLM "${_b}")
endforeach()

file(GLOB _logs "${BUILD_DIR}/*.spill.txt")
if (NOT _logs)
    message(FATAL_ERROR "check_spill_counts: no *.spill.txt under "
                        "'${BUILD_DIR}' -- the tpc-clang wrapper did not run")
endif()
list(SORT _logs)

set(_checked 0)
set(_failed 0)
set(_budgeted 0)
set(_budgeted_failed 0)
foreach (_log IN LISTS _logs)
    get_filename_component(_name "${_log}" NAME)
    string(REPLACE ".spill.txt" "" _obj "${_name}")
    string(REGEX REPLACE "_gaudi2$" "" _obj "${_obj}")
    file(READ "${_log}" _txt)

    # "the flag took" proof: the base report is always printed
    if (NOT _txt MATCHES "SLM used: [0-9]+ bytes")
        message(FATAL_ERROR "check_spill_counts: ${_obj}: no 'SLM used' line -- "
                            "-mllvm -spill-count did not take")
    endif()

    # counts (a kernel that uses no VRF prints no VRF line; that is 0).
    # NB the compiler says "1 VRF register used" in the singular.
    set(_vrf 0)
    if (_txt MATCHES "([0-9]+) VRF registers? used")
        set(_vrf ${CMAKE_MATCH_1})
    endif()
    set(_slm 0)
    if (_txt MATCHES "Spill SLM used: ([0-9]+) bytes")
        set(_slm ${CMAKE_MATCH_1})
    endif()
    set(_vlm 0)
    if (_txt MATCHES "Spill VLM used:.*: ([0-9]+) bytes")
        set(_vlm ${CMAKE_MATCH_1})
    endif()

    list(FIND _MAP "${_obj}" _is_budgeted)
    if (NOT _is_budgeted EQUAL -1)
        set(_bv ${_BUD_${_obj}_VRF})
        set(_ba ${_BUD_${_obj}_VLM})
        set(_bb ${_BUD_${_obj}_SLM})
        math(EXPR _budgeted "${_budgeted} + 1")
    else()
        set(_bv 40)
        set(_ba 0)
        set(_bb 0)
    endif()

    if (DEFINED SELFTEST)
        # demand failure at budget-1 on exactly the recorded rows
        if (NOT _is_budgeted EQUAL -1)
            math(EXPR _bv "${_bv} - 1")
            math(EXPR _ba "${_ba} - 1")
            math(EXPR _bb "${_bb} - 1")
        else()
            set(_bv 0)
        endif()
    endif()

    math(EXPR _checked "${_checked} + 1")
    set(_why "")
    if (_vrf GREATER _bv)
        set(_why "VRF ${_vrf} > budget ${_bv}")
    elseif (_vlm GREATER _ba)
        set(_why "spillVLM ${_vlm} B > budget ${_ba} B")
    elseif (_slm GREATER _bb)
        set(_why "spillSLM ${_slm} B > budget ${_bb} B")
    endif()
    if (_why)
        math(EXPR _failed "${_failed} + 1")
        if (NOT _is_budgeted EQUAL -1)
            math(EXPR _budgeted_failed "${_budgeted_failed} + 1")
        endif()
        if (DEFINED SELFTEST)
            # h93: in SELFTEST mode these rejections are the EXPECTED outcome.
            # SEND_ERROR poisons the process exit code, so a selftest that
            # correctly rejects every row still "failed" as a ctest. The
            # pass/fail decision is the FINAL check below, not this loop.
            message(STATUS "check_spill_counts[selftest]: ${_obj}: ${_why}")
        else()
            message(SEND_ERROR "check_spill_counts: ${_obj}: ${_why}")
        endif()
    endif()
endforeach()

if (DEFINED SELFTEST)
    if (NOT _budgeted_failed EQUAL _budgeted)
        message(FATAL_ERROR "check_spill_counts SELFTEST: only ${_budgeted_failed}/${_budgeted} "
                            "recorded rows were rejected at budget-1 -- the gate does not bite")
    endif()
    message(STATUS "check_spill_counts SELFTEST: ${_budgeted_failed}/${_budgeted} recorded rows "
                   "rejected at budget-1, ${_failed}/${_checked} objects in total (OK)")
else()
    if (_failed GREATER 0)
        message(FATAL_ERROR "check_spill_counts: ${_failed}/${_checked} objects over budget. "
                            "Either fix the kernel or record the measured figure in "
                            "kernels/spill_budgets.cmake with why it is accepted.")
    endif()
    message(STATUS "check_spill_counts: ${_checked} objects within budget")
endif()
