#!/bin/sh
# h90 (T13): tpc-clang wrapper that adds -mllvm -spill-count and writes the
# compiler's own register/spill report beside the object.
#
# Usage: tpc_clang_spill.sh <real-tpc-clang> <args...>
#
# The flag is CODEGEN-neutral: .text and .llvmbc are byte-identical with and
# without it (measured on all 132 objects, 2026-11-07). It is NOT md5-neutral:
# the flag is recorded in the object's .tpc_compiler section (the embedded cc1
# command line, +16 bytes), so the object md5 always moves. The object can
# therefore never be the control; the report is the deliverable.
#
# The log is keyed on the -o argument, falling back to the -c source when the
# invocation lets tpc-clang pick the output name (the first CMake foreach does).

real=$1
if [ -z "$real" ]; then
    echo "tpc_clang_spill: usage: $0 <real-tpc-clang> <args...>" >&2
    exit 2
fi
shift

obj=
src=
prev=
for a in "$@"; do
    case "$prev" in
        -o) obj=$a ;;
        -c) src=$a ;;
    esac
    prev=$a
done

if [ -n "$obj" ]; then
    log=${obj%.o}.spill.txt
elif [ -n "$src" ]; then
    log=$(basename "$src" .c).spill.txt
else
    log=
fi

if [ -z "$log" ]; then
    # no object in sight: still report, just do not capture
    "$real" -mllvm -spill-count "$@"
    exit $?
fi

# Publish the report atomically (h303): the POST_BUILD
# check_spill_counts.cmake globs *.spill.txt while the default parallel build
# may still be running another tpc-clang. A truncating redirect let the gate
# read a half-written report and FATAL on a missing "SLM used" line. Write to
# "<log>.tmp.$$" (never matched by *.spill.txt) and rename on success, so a
# reader sees either the previous full report or the new one, never a partial.
log_tmp="${log}.tmp.$$"
"$real" -mllvm -spill-count "$@" >"$log_tmp" 2>&1
st=$?
if [ "$st" -ne 0 ]; then
    # keep the diagnostics, but never publish a partial report
    cat "$log_tmp"
    rm -f "$log_tmp"
    exit "$st"
fi
mv -f "$log_tmp" "$log"
cat "$log"
exit 0
