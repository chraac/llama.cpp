#!/bin/sh
# compile_capture.sh -- run a compile, keep its output, keep its exit status.
#
#   sh compile_capture.sh <log-path> <command> [args...]
#
# The TPC compiler reports conditions that are invisible both to the simulator
# and to an isolated card run (a LUT-cache overflow is the delta block's: the
# kernel computes garbage for some special-function arguments while every other
# tool says it is fine). The only local signal is the compile output, so the
# build keeps it and a check script greps it -- the same pattern as
# check_no_vlm.cmake, which greps the disassembly for VLM spills.
#
# Invoked through `sh` on purpose: configure_file does not preserve the exec
# bit reliably.

log="$1"
shift

"$@" > "$log" 2>&1
rc=$?
cat "$log"
exit $rc
