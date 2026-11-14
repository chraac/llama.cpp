# check_word_counts.cmake — gate each shipped body's emitted cycle-word count
# against kernels/word_budgets.cmake (T5, h280).
#
# Why this exists: `tpcasm_slots.py` has counted emitted VLIW cycle-words since
# 2026-10-29, but no CI gate consumed it, so a body could regress in instruction
# count with every other gate green. This is the gate.
#
# Invoked as:
#   cmake -DBUILD_DIR=<kernel build dir> -DBUDGETS=<word_budgets.cmake> \
#         [-DSELFTEST=1] -P check_word_counts.cmake
#
# cycleWords (the definition the budget table uses): the LARGEST innermost-loop
# body word count in the object's built `.tpcasm`. The parser below mirrors
# `docker-gaudi/tools/tpcasm_slots.py` (parse -> find_loops -> innermost ->
# max body words) so the gate re-derives the table's number from the tree it is
# checking rather than trusting it.
#
# SELFTEST=1 lowers every recorded row by 1 and requires the gate to reject it
# (the h87 "a gate that cannot reject is not a gate" pattern). In SELFTEST mode
# the per-row rejections are the EXPECTED outcome and are reported with STATUS;
# the pass/fail decision is the final all-rows-rejected check.

if (NOT DEFINED BUILD_DIR)
    message(FATAL_ERROR "check_word_counts: BUILD_DIR is not set")
endif()
if (NOT DEFINED BUDGETS)
    set(BUDGETS "${CMAKE_CURRENT_LIST_DIR}/word_budgets.cmake")
endif()
if (NOT EXISTS "${BUDGETS}")
    message(FATAL_ERROR "check_word_counts: no budget file at '${BUDGETS}'")
endif()
include(${BUDGETS})

# ---------------------------------------------------------------------------
# _wc_cycle_words(<asm> <out_var>)
#   Parse one .tpcasm, find every loop (forward `loop ...,target` and backward
#   `jmpr target`), keep the innermost loops, and return the max body length.
# ---------------------------------------------------------------------------
function(_wc_cycle_words asm out_var)
    file(READ "${asm}" _txt)
    string(REPLACE "\r" "" _txt "${_txt}")
    # Protect the instruction-slot separator ';' before listifying the lines,
    # and the newline as an empty-argument-safe token.
    string(REPLACE "\n" "@NL@" _txt "${_txt}")
    string(REPLACE ";" "@SC@" _txt "${_txt}")
    string(REPLACE "@NL@" ";" _lines "${_txt}")

    set(_started FALSE)
    set(_label "")
    set(_word_label)
    set(_word_raw)

    foreach (_ln IN LISTS _lines)
        string(REPLACE "\t" " " _ln "${_ln}")
        string(STRIP "${_ln}" _s)
        if (_s STREQUAL "")
            continue()
        endif()
        if (_s MATCHES "^TPC architecture")
            continue()
        endif()
        if (_s STREQUAL "Disassembly of section .text:")
            continue()
        endif()

        set(_is_label FALSE)
        set(_lab "")
        if (_s MATCHES "^[.A-Za-z0-9_$]+:[ ]*$")
            set(_is_label TRUE)
            string(REGEX REPLACE ":[ ]*$" "" _lab "${_s}")
        endif()

        # parse(): the first main:/label line turns parsing on
        if (_s STREQUAL "main:" OR (_is_label AND NOT _started))
            set(_started TRUE)
        endif()
        if (_is_label)
            set(_label "${_lab}")
            continue()
        endif()
        if (NOT _started)
            continue()
        endif()
        if (_s MATCHES "^\\./" OR _s MATCHES "^file format")
            continue()
        endif()

        if (_label STREQUAL "")
            list(APPEND _word_label "-")     # '-' = no label (empty list elems)
        else()
            list(APPEND _word_label "${_label}")
        endif()
        list(APPEND _word_raw "${_s}")
    endforeach()

    list(LENGTH _word_raw _nw)
    if (_nw EQUAL 0)
        set(${out_var} "" PARENT_SCOPE)
        return()
    endif()

    # label -> word index, first occurrence wins (tpcasm_slots.find_loops)
    set(_i 0)
    while (_i LESS _nw)
        list(GET _word_label ${_i} _wl)
        if (NOT _wl STREQUAL "-")
            string(REPLACE "." "_" _lkey "${_wl}")
            if (NOT DEFINED _LP_${_lkey})
                set(_LP_${_lkey} ${_i})
            endif()
        endif()
        math(EXPR _i "${_i} + 1")
    endwhile()

    set(_ls)
    set(_le)
    set(_i 0)
    while (_i LESS _nw)
        list(GET _word_raw ${_i} _raw)
        string(REGEX REPLACE "//.*$" "" _code "${_raw}")
        # split into the four VLIW slots on the protected slot separator
        string(REPLACE "@SC@" "|" _code "${_code}")
        string(REPLACE "|" ";" _code "${_code}")
        foreach (_slot IN LISTS _code)
            string(STRIP "${_slot}" _sl)
            if (_sl STREQUAL "" OR _sl STREQUAL "nop")
                continue()
            endif()
            string(REGEX MATCH "^[^ ]+" _op "${_sl}")

            if (_op STREQUAL "loop")
                if (_sl MATCHES ",[ ]*([.A-Za-z0-9_$]+)[ ]*$")
                    set(_tgt "${CMAKE_MATCH_1}")
                    string(REPLACE "." "_" _tkey "${_tgt}")
                    if (DEFINED _LP_${_tkey})
                        set(_lp ${_LP_${_tkey}})
                        math(EXPR _start "${_i} + 1")
                        if (_lp GREATER _start)
                            list(APPEND _ls ${_start})
                            list(APPEND _le ${_lp})
                        endif()
                    endif()
                endif()
            elseif (_op STREQUAL "jmpr")
                if (_sl MATCHES "jmpr[ ]+([.A-Za-z0-9_$]+)")
                    set(_tgt "${CMAKE_MATCH_1}")
                    string(REPLACE "." "_" _tkey "${_tgt}")
                    if (DEFINED _LP_${_tkey})
                        set(_lp ${_LP_${_tkey}})
                        if (_lp LESS _i)
                            list(APPEND _ls ${_lp})
                            list(APPEND _le ${_i})
                        endif()
                    endif()
                endif()
            endif()
        endforeach()
        math(EXPR _i "${_i} + 1")
    endwhile()

    list(LENGTH _ls _nl)
    if (_nl EQUAL 0)
        set(${out_var} "" PARENT_SCOPE)
        return()
    endif()

    # innermost: keep a loop that contains no other loop; take the max body.
    set(_max 0)
    set(_i 0)
    while (_i LESS _nl)
        list(GET _ls ${_i} _is)
        list(GET _le ${_i} _ie)
        set(_nested FALSE)
        set(_j 0)
        while (_j LESS _nl)
            if (NOT _j EQUAL _i)
                list(GET _ls ${_j} _js)
                list(GET _le ${_j} _je)
                set(_contains FALSE)
                # `a` (i) contains `b` (j) when a.start <= b.start and
                # b.end <= a.end, with the ranges not identical; such an `a`
                # is an outer loop, not an innermost one.
                if (_is LESS_EQUAL _js)
                    if (_je LESS_EQUAL _ie)
                        if (_is EQUAL _js)
                            if (NOT _je EQUAL _ie)
                                set(_contains TRUE)
                            endif()
                        else()
                            set(_contains TRUE)
                        endif()
                    endif()
                endif()
                if (_contains)
                    set(_nested TRUE)
                endif()
            endif()
            math(EXPR _j "${_j} + 1")
        endwhile()
        if (NOT _nested)
            math(EXPR _w "${_ie} - ${_is}")
            if (_w GREATER _max)
                set(_max ${_w})
            endif()
        endif()
        math(EXPR _i "${_i} + 1")
    endwhile()

    set(${out_var} ${_max} PARENT_SCOPE)
endfunction()

# ---- budget map -------------------------------------------------------------
set(_MAP)
foreach (_row IN LISTS WORD_BUDGETS)
    string(REGEX REPLACE "[ \t]+" ";" _f "${_row}")
    list(LENGTH _f _n)
    if (NOT _n EQUAL 2)
        message(FATAL_ERROR "check_word_counts: bad budget row '${_row}' "
                            "(want 'object cycleWords')")
    endif()
    list(GET _f 0 _o)
    list(GET _f 1 _c)
    if (NOT _c MATCHES "^[0-9]+$")
        message(FATAL_ERROR "check_word_counts: bad cycleWords '${_c}' for '${_o}'")
    endif()
    list(FIND _MAP "${_o}" _dup)
    if (NOT _dup EQUAL -1)
        message(FATAL_ERROR "check_word_counts: duplicate budget for '${_o}'")
    endif()
    list(APPEND _MAP "${_o}")
    set(_BUD_${_o} "${_c}")
endforeach()
if (NOT _MAP)
    message(FATAL_ERROR "check_word_counts: no budget rows in '${BUDGETS}'")
endif()

set(_checked 0)
set(_failed 0)
set(_rejected 0)
foreach (_o IN LISTS _MAP)
    set(_asm "${BUILD_DIR}/${_o}_gaudi2.tpcasm")
    if (NOT EXISTS "${_asm}")
        message(FATAL_ERROR "check_word_counts: ${_o}: no built dump '${_asm}' -- "
                            "build the kernel before running the word gate")
    endif()
    _wc_cycle_words("${_asm}" _cw)
    if (_cw STREQUAL "" OR NOT _cw MATCHES "^[0-9]+$")
        message(FATAL_ERROR "check_word_counts: ${_o}: no loop found in '${_asm}' -- "
                            "cannot re-derive cycleWords")
    endif()

    set(_bud "${_BUD_${_o}}")
    math(EXPR _checked "${_checked} + 1")
    if (DEFINED SELFTEST)
        math(EXPR _bud "${_bud} - 1")
    endif()

    if (_cw GREATER _bud)
        math(EXPR _failed "${_failed} + 1")
        if (DEFINED SELFTEST)
            # expected: the recorded value at one below must be rejected
            math(EXPR _rejected "${_rejected} + 1")
            message(STATUS "check_word_counts[selftest]: ${_o}: ${_cw} cw > "
                           "budget ${_bud} (recorded-1) -> rejected")
        else()
            message(SEND_ERROR "check_word_counts: ${_o}: ${_cw} cycle-words > "
                               "budget ${_bud}")
        endif()
    endif()
endforeach()

if (DEFINED SELFTEST)
    if (NOT _rejected EQUAL _checked)
        message(FATAL_ERROR "check_word_counts SELFTEST: only ${_rejected}/${_checked} "
                            "recorded rows were rejected at budget-1 -- the gate does not bite")
    endif()
    message(STATUS "check_word_counts SELFTEST: ${_rejected}/${_checked} recorded rows "
                   "rejected at budget-1 (OK)")
else()
    if (_failed GREATER 0)
        message(FATAL_ERROR "check_word_counts: ${_failed}/${_checked} bodies over budget. "
                            "Either fix the body or record the measured figure in "
                            "kernels/word_budgets.cmake with why it is accepted.")
    endif()
    message(STATUS "check_word_counts: ${_checked} bodies within budget")
endif()
