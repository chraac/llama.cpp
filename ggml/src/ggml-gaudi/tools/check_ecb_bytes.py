#!/usr/bin/env python3
"""h294 gate: the raw-dispatch seam's silent failure modes, as bytes.

Two things h292 made reachable but not gated:

  1. the scheduler ring program. `build_compute_launch()` emits a 48-byte
     program with the ALLOC_BARRIER_V2 / DISPATCH_BARRIER pair when the raw
     form carries a target_value: TPC is group 1 / target 25, the MME is
     group 0 / target 5. A one-field drift in that program (wrong engine
     group, wrong completion target, a moved barrier field) is invisible to
     every functional test -- the CB still executes and the numbers are
     right until the wrong engine or completion queue is signalled.
     h317: the alloc barrier is THREE dwords (the G2 header under-declares
     it; the Gaudi3 packet adds degrade/discard mcid counts). The structure
     is pinned from production's captured program
     `h267probe/cap/ccb_00000a00_00000a2c.bin`: alloc 12 B, its third dword
     = 1, the dispatch packet at +12. An 8-B alloc barrier shifts the FW's
     parse by one dword and the dispatch is never seen, so the gate proves
     it REJECTS that regression.
  2. the mock carrier dump. `gaudi-bringup raw_dispatch` prints the five
     fields the card arm submits (group / qid / target / size / offset), the
     CB md5, and the TPC control dump twice (seam off, seam on). A seam that
     leaves the TPC bytes identical is only proven by comparing those dumps;
     a seam that prints the wrong MME field is only caught by pinning them.

This tool is INDEPENDENT of the C++ encoders: it re-derives both 48-byte
programs from the field table below, then cross-checks the result against the
byte vectors h292 pinned in `tests/test-gaudi-ecb-list.cpp` (the MME golden
array is byte-exact; the TPC test pins seven words). It then proves its own
comparisons bite: every one-byte flip of each program, and every one-field
perturbation of the expected mock dump, must be REJECTED before the gate may
pass. A gate that accepts a planted regression is vacuous and fails here.

Provenance of the pinned md5s (h292's commit pins the program *bytes*, not an
md5; this is the h294 plan/source correction): both digests were re-derived
from those pinned vectors at dev 3e415874a. They are not copied from any plan
or record.

Usage (the ctest entry passes --tree and --bringup):
    python3 check_ecb_bytes.py [--tree <ggml-gaudi dir>]
                               [--bringup <gaudi-bringup path>] [--require-mock]
                               [--log <captured raw_dispatch log>]

  --bringup      run `<bringup> raw_dispatch` (mock launcher, no card) and
                 gate its output. --log replays a captured log instead (used
                 for a card-free re-check; the ctest uses --bringup).
  --require-mock exit 1 when the mock gate did not run (so a missing binary
                 cannot silently reduce this to the byte half).

Exit 0 on every assertion (including the planted-regression checks), 1 on a
finding, 2 on a usage error.
"""

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# The field table (vendor/scal/gaudi2_stream_pkts.h, gaudi-ecb-list.{h,cpp},
# h292's measured carrier). Values are the wire contract, so they are pinned
# here rather than read back from the tree: a change must move this gate too.
# ---------------------------------------------------------------------------
SCHED_CMD_UPDATE_RECIPE_BASE_V2 = 9
SCHED_CMD_ALLOC_BARRIER_V2 = 6
SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 = 7
SCHED_CMD_DISPATCH_BARRIER = 3
SCHED_CMD_FENCE_INC_IMMEDIATE = 4

SCHED_GROUP_MME_COMPUTE = 0
SCHED_GROUP_TPC_COMPUTE = 1

CORE_REGION_PCI = 0x90000000
ARC_HOST_WINDOW_HPAGE = 0xFFF0F80000000000
RECIPE_BASE = ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI  # 0xFFF0F80090000000
RECIPE_BASE_INDEX = 0  # RECIPE_IDX_PATCHING
DYNAMIC_LIST_CORE_ADDR = CORE_REGION_PCI + 0x10000
STATIC_LIST_CORE_ADDR = CORE_REGION_PCI + 0x10100
STATIC_LIST_OFFSET = STATIC_LIST_CORE_ADDR - DYNAMIC_LIST_CORE_ADDR

ALLOC_COMP_GROUP_INDEX = 0
ALLOC_REL_SO_SET = 1
ALLOC_ALLOCATE_SO_SET = 1
ALLOC_NUM_ENGINE_GROUPS = 1
# dword2 of the alloc barrier. Production's capture carries 0x00000001
# (degrade=1, discard=0); h289 emitted the same dword and the GEMM retired.
ALLOC_DEGRADE_MCID_COUNT = 1
ALLOC_DISCARD_MCID_COUNT = 0
DISPATCH_WATCHDOG = 0
DISPATCH_NUM_ENGINE_GROUPS = 1

# 16 (update) + 12 (alloc barrier) + 12 (dispatch) + 8 (dispatch barrier)
PROGRAM_BYTES = 48

# Structural pins from the captured production program
# (run_logs/gaudi/device/h267probe/cap/ccb_00000a00_00000a2c.bin, 44 B):
#   0x41804806 / 03020100 / 00000001 / 0000c007 ...
# i.e. the alloc barrier is 12 B, its third dword is 1, and the dispatch
# packet follows at +12.
CAPTURE_ALLOC_BYTES = 12
CAPTURE_ALLOC_DWORD2 = 1
CAPTURE_DISPATCH_OFFSET = 12  # from the alloc barrier's start

# Re-derived at dev 7c8c8c462 from the h317-pinned vectors (see the docstring);
# h317 moved the alloc barrier to 12 B (44 -> 48), so both digests moved.
PINNED_PROGRAM_MD5 = {
    "tpc": "f2dc84904c20ebeab1b3bee3617741fa",
    "mme": "6fec0756716b0f810259e72008f6941a",
}

# The mock's TPC control dump (13 [gaudi-desc] lines), h292. Both the seam-off
# and seam-on block hash to this; a functional pass with different TPC bytes is
# a regression.
TPC_CONTROL_LINES = 13
PINNED_TPC_CONTROL_MD5 = "1830e72b94e1d4b5d0cbf718e5b30955"

# The MME carrier the raw seam must print (h292; CB identity from h289).
EXPECTED_RAW = {
    "engine_group": 0,
    "qid": 16,
    "arc_cpu": 31,
    "target_value": 5,
    "cmpt_group": 0,
    "cb_bytes": 768,
    "recipe_base_index": 0,
    "addr_offset": 0x820,
    "size": 768,
    "cpu_index": 254,
    "word0": 0x0300FE04,
    "cb_md5": "6e550409f220be04582c20502a57a6ba",
}


def u32(word):
    return int(word & 0xFFFFFFFF).to_bytes(4, "little")


def build_update_recipe_base(engine_group):
    # UPDATE_RECIPE_BASE_V2: opcode:5 | num_addrs:3 | num_groups:8 | indices:16,
    # then engine_group_type[4], then one u64 address.
    word0 = ((SCHED_CMD_UPDATE_RECIPE_BASE_V2 & 0x1F) | ((1 & 0x7) << 5) |
             ((1 & 0xFF) << 8) | ((RECIPE_BASE_INDEX & 0xF) << 16))
    return u32(word0) + u32(engine_group) + int(RECIPE_BASE).to_bytes(8, "little")


def build_alloc_barrier(target_value, engine_group):
    word0 = ((SCHED_CMD_ALLOC_BARRIER_V2 & 0x1F) |
             ((ALLOC_COMP_GROUP_INDEX & 0xF) << 5) |
             ((target_value & 0x3FFF) << 9) |
             ((ALLOC_REL_SO_SET & 1) << 23) |
             ((ALLOC_ALLOCATE_SO_SET & 1) << 24) |
             ((0 & 1) << 25) |  # b2b_exec_with_no_fence
             ((ALLOC_NUM_ENGINE_GROUPS & 0xF) << 28))
    word1 = (engine_group & 0xFF)
    word2 = ((ALLOC_DEGRADE_MCID_COUNT & 0xFFFF) |
             ((ALLOC_DISCARD_MCID_COUNT & 0xFFFF) << 16))
    return u32(word0) + u32(word1) + u32(word2)


def build_dispatch(engine_group):
    # single_static_chunk = single_dynamic_chunk = true; no cmpt stream, no GC nop
    word0 = ((SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 & 0x1F) |
             ((engine_group & 0xF) << 10) | (1 << 14) | (1 << 15))
    word1 = (STATIC_LIST_OFFSET >> 8) & 0xFFFF
    # h627: `reserved2:8` precedes `dynamic_ecb_list_addr_256:24`
    # (gaudi2_arc_sched_packets.h:241-248) and scal writes addr >> 8
    # (sched_pkts.cpp:107), so the wire dword is ((addr >> 8) & 0xFFFFFF) << 8.
    word2 = ((DYNAMIC_LIST_CORE_ADDR >> 8) & 0xFFFFFF) << 8
    return u32(word0) + u32(word1) + u32(word2)


def build_dispatch_barrier(engine_group):
    word0 = ((SCHED_CMD_DISPATCH_BARRIER & 0x1F) |
             ((DISPATCH_WATCHDOG & 0x7FFF) << 5) |
             ((DISPATCH_NUM_ENGINE_GROUPS & 0xFF) << 24))
    word1 = (engine_group & 0xFF)
    return u32(word0) + u32(word1)


def build_program(engine_group, target_value):
    return (build_update_recipe_base(engine_group) +
            build_alloc_barrier(target_value, engine_group) +
            build_dispatch(engine_group) +
            build_dispatch_barrier(engine_group))


# ---------------------------------------------------------------------------
# h627 — the E1 launch-program form (GGML_GAUDI_MME_SHAPE=e1)
#
# The two-chunk, two-engine MME carrier proven on the card. Every packet below
# is the probe's: docker-gaudi/h402_c_fp16_probe.c append_launch plus the two
# §11.104.1 additions in h495_sob_probe.c append_launch_formA/arm B. The one
# field where the working carrier and the shipped default helper differ is the
# dispatch's dynamic address: the packet declares reserved2:8 BEFORE the
# 24-bit field (gaudi2_arc_sched_packets.h:241-248) and scal assigns
# dynamic_ecb_list_addr_256 = dynamicEcbListAddr >> 8 (sched_pkts.cpp:107), so
# the wire dword is (addr >> 8) << 8. h495 arm_B's measured dispatch dword2 is
# 0x52008400 for a 0x52008400 dynamic core address. E1 must emit that form;
# the shipped 48-B program (bits 0..23) is untouched.
# ---------------------------------------------------------------------------
FENCE_INC_BYTES = 4
E1_DYNAMIC_LIST_CORE_ADDR = CORE_REGION_PCI + 0x10000   # 0x90010000
E1_STATIC_LIST_CORE_ADDR = CORE_REGION_PCI + 0x10100
E1_ENG_OFFSET_BYTES = 256                               # one 256-B chunk
E1_PROGRAM_BYTES = 80
E1_RECIPE_BASE_INDEX2 = 2                               # ARC_FW_IDX_DYNAMIC_ADDR_BASE
# (name, offset, bytes) in the 80-B program
E1_PACKETS = (
    ("update2", 0, 24),
    ("nop", 24, 8),
    ("alloc", 32, 12),
    ("dispatch", 44, 12),
    ("dispatch_barrier", 56, 8),
    ("fence_inc", 64, 4),
    ("release", 68, 12),
)
# the probe frame: 3 PDMA chunk pairs (6 x 36 B) + an 8-B ring-window pad +
# the 80-B launch (run_logs/gaudi/device/arm_B.log:30, "rep0[76] @216").
E1_PDMA_BYTES = 6 * 36
E1_RING_PAD_BYTES = 8
E1_FRAME_BYTES = E1_PDMA_BYTES + E1_RING_PAD_BYTES + E1_PROGRAM_BYTES  # 304


def build_update_recipe_base_2(engine_group):
    # num_addrs = 2, indices {0, ARC_FW_IDX_DYNAMIC_ADDR_BASE}, one group,
    # both bases = the recipe base.
    indices_word = (RECIPE_BASE_INDEX & 0xF) | ((E1_RECIPE_BASE_INDEX2 & 0xF) << 4)
    word0 = ((SCHED_CMD_UPDATE_RECIPE_BASE_V2 & 0x1F) | ((2 & 0x7) << 5) |
             ((1 & 0xFF) << 8) | (indices_word << 16))
    base = int(RECIPE_BASE).to_bytes(8, "little")
    return u32(word0) + u32(engine_group) + base + base


def build_dispatch_e1(engine_group):
    # single_static_chunk = single_dynamic_chunk = 1; offset = one 256-B chunk;
    # per-engine offset = one 256-B chunk; dynamic in bits 8..31.
    word0 = ((SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 & 0x1F) |
             ((engine_group & 0xF) << 10) | (1 << 14) | (1 << 15))
    word1 = ((((E1_STATIC_LIST_CORE_ADDR - E1_DYNAMIC_LIST_CORE_ADDR) >> 8) & 0xFFFF) |
             (((E1_ENG_OFFSET_BYTES >> 8) & 0xFFFF) << 16))
    word2 = (((E1_DYNAMIC_LIST_CORE_ADDR >> 8) & 0xFFFFFF) << 8)
    return u32(word0) + u32(word1) + u32(word2)


def build_alloc_barrier_release(engine_group):
    # the trailing release-only barrier: dword0 0x10800A06
    word0 = ((SCHED_CMD_ALLOC_BARRIER_V2 & 0x1F) |
             ((ALLOC_COMP_GROUP_INDEX & 0xF) << 5) |
             ((5 & 0x3FFF) << 9) |
             (1 << 23) | (0 << 24) | (0 << 25) | ((1 & 0xF) << 28))
    word1 = (engine_group & 0xFF)
    word2 = ((ALLOC_DEGRADE_MCID_COUNT & 0xFFFF) |
             ((ALLOC_DISCARD_MCID_COUNT & 0xFFFF) << 16))
    return u32(word0) + u32(word1) + u32(word2)


def build_alloc_barrier_e1(engine_group):
    # the E1 lifecycle: allocate the SO set, never free it here (rel=0, alloc=1)
    word0 = ((SCHED_CMD_ALLOC_BARRIER_V2 & 0x1F) |
             ((ALLOC_COMP_GROUP_INDEX & 0xF) << 5) |
             ((5 & 0x3FFF) << 9) |
             (0 << 23) | (1 << 24) | (0 << 25) | ((1 & 0xF) << 28))
    word1 = (engine_group & 0xFF)
    word2 = ((ALLOC_DEGRADE_MCID_COUNT & 0xFFFF) |
             ((ALLOC_DISCARD_MCID_COUNT & 0xFFFF) << 16))
    return u32(word0) + u32(word1) + u32(word2)


def build_e1_program(engine_group):
    return (build_update_recipe_base_2(engine_group) +
            u32(0x00000025) + u32(0) +          # sched NOP, padding 1 + pad dword
            build_alloc_barrier_e1(engine_group) +
            build_dispatch_e1(engine_group) +
            build_dispatch_barrier(engine_group) +
            u32(SCHED_CMD_FENCE_INC_IMMEDIATE & 0x1F) +
            build_alloc_barrier_release(engine_group))


def md5_hex(data):
    return hashlib.md5(data).hexdigest()


def strip_comments(text):
    return re.sub(r"//[^\n]*", "", text)


# ---------------------------------------------------------------------------
# cross-checks against the h292 byte vectors (the tree's own pins)
# ---------------------------------------------------------------------------
def parse_tree_pins(tree):
    test_path = tree / "tests" / "test-gaudi-ecb-list.cpp"
    header_path = tree / "gaudi-ecb-list.h"
    vendor_path = tree / "vendor" / "scal" / "gaudi2_stream_pkts.h"
    for path in (test_path, header_path, vendor_path):
        if not path.is_file():
            raise SystemExit("check_ecb_bytes: missing '%s'" % path)

    test_src = strip_comments(test_path.read_text(encoding="utf-8", errors="replace"))
    header_src = header_path.read_text(encoding="utf-8", errors="replace")
    vendor_src = vendor_path.read_text(encoding="utf-8", errors="replace")

    pins = {}

    # the MME barrier golden pins all 48 bytes
    mme_block = re.search(
        r"TEST\(GaudiEcbList,\s*ComputeLaunchWithMmeBarriersGolden\).*?"
        r"const uint8_t golden\[\]\s*=\s*\{(.*?)\};",
        test_src, re.DOTALL)
    if not mme_block:
        raise SystemExit("check_ecb_bytes: MME golden array not found in test-gaudi-ecb-list.cpp")
    pins["mme_bytes"] = bytes(int(b, 16) for b in re.findall(r"0x([0-9A-Fa-f]{2})", mme_block.group(1)))

    # h627 — the E1 golden pins all 80 bytes
    e1_block = re.search(
        r"TEST\(GaudiEcbList,\s*ComputeLaunchE1Golden\).*?"
        r"const uint8_t golden\[\]\s*=\s*\{(.*?)\};",
        test_src, re.DOTALL)
    if not e1_block:
        raise SystemExit("check_ecb_bytes: E1 golden array not found in test-gaudi-ecb-list.cpp")
    pins["e1_bytes"] = bytes(int(b, 16) for b in re.findall(r"0x([0-9A-Fa-f]{2})", e1_block.group(1)))

    # the TPC barrier test pins selected words of the same program
    tpc_block = re.search(
        r"TEST\(GaudiEcbList,\s*ComputeLaunchWithTpcBarriersGolden\).*?\n\}",
        test_src, re.DOTALL)
    if not tpc_block:
        raise SystemExit("check_ecb_bytes: TPC barrier test not found in test-gaudi-ecb-list.cpp")
    pins["tpc_words"] = {int(idx): int(word, 16) for word, idx in
                         re.findall(r"EXPECT_EQ\(0x([0-9A-Fa-f]+)u,\s*w\[(\d+)\]\)", tpc_block.group(0))}

    # the packet widths the program size is derived from
    def const(name, src):
        m = re.search(r"constexpr\s+uint32_t\s+%s\s*=\s*(\d+)\s*;" % re.escape(name), src)
        if not m:
            raise SystemExit("check_ecb_bytes: constant %s not found" % name)
        return int(m.group(1))

    pins["alloc_words"] = const("ALLOC_BARRIER_V2_WORDS", header_src)
    pins["dispatch_words"] = const("DISPATCH_BARRIER_WORDS", header_src)
    pins["update_header_words"] = const("SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS", vendor_src)
    pins["dispatch_ecb_words"] = const("SCHED_PKT_DISPATCH_ECB_LIST_WORDS", vendor_src)
    return pins


def _capture_structure_findings(program, hdr):
    """The captured program's structure, independent of our writer."""
    findings = []
    if len(program) < hdr + CAPTURE_DISPATCH_OFFSET + 4:
        findings.append("program too short for the capture structure")
        return findings
    if (int.from_bytes(program[hdr:hdr + 4], "little") & 0x1F) != SCHED_CMD_ALLOC_BARRIER_V2:
        findings.append("the alloc barrier does not start at +%d" % hdr)
    d2 = int.from_bytes(program[hdr + 8:hdr + 12], "little")
    if d2 != CAPTURE_ALLOC_DWORD2:
        findings.append("alloc barrier dword2 = 0x%08x, the capture's is 0x%08x"
                        % (d2, CAPTURE_ALLOC_DWORD2))
    disp_at = hdr + CAPTURE_DISPATCH_OFFSET
    if (int.from_bytes(program[disp_at:disp_at + 4], "little") & 0x1F) != \
            SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3:
        findings.append("the dispatch packet does not follow the %d-B alloc barrier at +%d"
                        % (CAPTURE_ALLOC_BYTES, disp_at))
    return findings


def check_capture_structure(name, program, hdr, errors):
    """Pin the captured program's shape: alloc 12 B, third dword 1, dispatch
    at +12. Then prove an 8-B (one-dword) alloc barrier and a moved third
    dword are both REJECTED -- otherwise the structural gate is vacuous."""
    for finding in _capture_structure_findings(program, hdr):
        errors.append("%s: capture structure: %s" % (name, finding))

    regressed = program[:hdr] + program[hdr:hdr + 8] + program[hdr + CAPTURE_ALLOC_BYTES:]
    if not _capture_structure_findings(regressed, hdr):
        errors.append("%s: an 8-B alloc barrier is ACCEPTED (vacuous structural gate)" % name)

    moved = bytearray(program)
    moved[hdr + 8] ^= 0x02  # degrade 1 -> 3 in dword2
    if not _capture_structure_findings(bytes(moved), hdr):
        errors.append("%s: a moved alloc-barrier dword2 is ACCEPTED (vacuous structural gate)" % name)


def check_program(name, program, pins, errors):
    pinned = PINNED_PROGRAM_MD5[name]
    if len(program) != PROGRAM_BYTES:
        errors.append("%s program is %d bytes, expected %d" % (name, len(program), PROGRAM_BYTES))
        return
    got = md5_hex(program)
    if got != pinned:
        errors.append("%s program md5 %s != pinned %s" % (name, got, pinned))
    # every one-byte flip must be rejected; a single accepted flip means the
    # comparison is not a gate
    for i in range(len(program)):
        flipped = bytearray(program)
        flipped[i] ^= 0x01
        if md5_hex(bytes(flipped)) == pinned:
            errors.append("%s: a one-byte flip at %d is ACCEPTED (vacuous gate)" % (name, i))
            break
    # against the tree's own byte vectors
    if name == "mme":
        golden = pins["mme_bytes"]
        if len(golden) != PROGRAM_BYTES:
            errors.append("MME golden vector is %d bytes, expected %d" % (len(golden), PROGRAM_BYTES))
        elif program != golden:
            diff = [i for i in range(len(golden)) if program[i] != golden[i]]
            errors.append("MME program differs from the h292 golden at bytes %s" % diff)
        for i in range(len(golden)):
            flipped = bytearray(golden)
            flipped[i] ^= 0x01
            if bytes(flipped) == program:
                errors.append("MME golden: a one-byte flip at %d is ACCEPTED by the byte compare" % i)
                break
    else:
        words = [int.from_bytes(program[4 * i:4 * i + 4], "little") for i in range(PROGRAM_BYTES // 4)]
        if not pins["tpc_words"]:
            errors.append("TPC barrier test pins no words")
        for idx, want in sorted(pins["tpc_words"].items()):
            if idx >= len(words) or words[idx] != want:
                errors.append("TPC program word[%d] = 0x%08x, the h292 pin is 0x%08x"
                              % (idx, words[idx] if idx < len(words) else -1, want))
        # a flip in any pinned word must be rejected by the same compare
        for idx, want in pins["tpc_words"].items():
            flipped = words[:]
            flipped[idx] ^= 0x01
            if all(flipped[i] == pins["tpc_words"][i] for i in pins["tpc_words"]):
                errors.append("TPC word pin: a one-byte flip in word[%d] is ACCEPTED" % idx)
                break


# ---------------------------------------------------------------------------
# h627 — the E1 program: size, packet offsets, field values, the wire
# position of the dynamic address, and the probe's 304-B frame arithmetic.
# ---------------------------------------------------------------------------
def check_e1_program(program, pins, errors):
    if len(program) != E1_PROGRAM_BYTES:
        errors.append("E1 program is %d bytes, expected %d" % (len(program), E1_PROGRAM_BYTES))
        return
    # the packet table
    for name, off, size in E1_PACKETS:
        if off + size > len(program):
            errors.append("E1 packet %s [%d..%d] exceeds the program" % (name, off, off + size))
            continue
        if (program[off] & 0x1F) != {
                "update2": SCHED_CMD_UPDATE_RECIPE_BASE_V2,
                "nop": 5,
                "alloc": SCHED_CMD_ALLOC_BARRIER_V2,
                "dispatch": SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3,
                "dispatch_barrier": SCHED_CMD_DISPATCH_BARRIER,
                "fence_inc": SCHED_CMD_FENCE_INC_IMMEDIATE,
                "release": SCHED_CMD_ALLOC_BARRIER_V2}[name]:
            errors.append("E1 packet %s does not start at +%d" % (name, off))
    # the update carries 2 addrs, indices {0,2}, one group
    if program[0] != 0x49 or program[1] != 0x01 or program[2] != 0x20 or program[3] != 0x00:
        errors.append("E1 update dword0 is not 0x00200149 (2 addrs, indices {0,2})")
    # the dispatch's dynamic address is in bits 8..31 (wire = (addr>>8)<<8)
    disp_w2 = int.from_bytes(program[52:56], "little")
    want_w2 = ((E1_DYNAMIC_LIST_CORE_ADDR >> 8) & 0xFFFFFF) << 8
    if disp_w2 != want_w2:
        errors.append("E1 dispatch dword2 = 0x%08x, the high-24 wire form is 0x%08x"
                      % (disp_w2, want_w2))
    low24 = int.from_bytes(program[52:56], "little") == ((E1_DYNAMIC_LIST_CORE_ADDR >> 8) & 0xFFFFFF)
    if low24:
        errors.append("E1 dispatch dword2 is the low-24 helper form, not the proven wire form")
    # the release-only barrier
    if int.from_bytes(program[68:72], "little") != 0x10800A06:
        errors.append("E1 release-only barrier dword0 is not 0x10800A06")
    # every one-byte flip must change the program (the golden compare bites)
    pinned = md5_hex(program)
    for i in range(len(program)):
        flipped = bytearray(program)
        flipped[i] ^= 0x01
        if md5_hex(bytes(flipped)) == pinned:
            errors.append("E1: a one-byte flip at %d is ACCEPTED" % i)
            break
    # against the tree's own 80-byte vector
    golden = pins["e1_bytes"]
    if len(golden) != E1_PROGRAM_BYTES:
        errors.append("E1 golden vector is %d bytes, expected %d" % (len(golden), E1_PROGRAM_BYTES))
    elif program != golden:
        diff = [i for i in range(len(golden)) if program[i] != golden[i]]
        errors.append("E1 program differs from the tree golden at bytes %s" % diff)
    # the probe frame: 216 (3 PDMA chunk pairs) + 8 pad + 80 = 304
    if E1_PDMA_BYTES + E1_RING_PAD_BYTES + len(program) != E1_FRAME_BYTES:
        errors.append("E1 frame is not 304 B")


# ---------------------------------------------------------------------------
# the mock carrier gate
# ---------------------------------------------------------------------------
RAW_RES = {
    "engine_group": re.compile(
        r"\[gaudi-raw\] engine_group=(\d+) qid=(\d+) arc_cpu=(\d+) target_value=(\d+) cmpt_group=(\d+)"),
    "cb": re.compile(
        r"\[gaudi-raw\] cb va=0x([0-9A-Fa-f]+) bytes=(\d+) recipe_base=0x([0-9A-Fa-f]+) "
        r"index=(\d+) addr_offset=0x([0-9A-Fa-f]+)"),
    "static_desc": re.compile(
        r"\[gaudi-raw\] static_desc size=(\d+) addr_offset=0x([0-9A-Fa-f]+) "
        r"cpu_index=(\d+) word0=0x([0-9A-Fa-f]+)"),
    "cb_md5": re.compile(r"\[gaudi-raw\] cb md5=([0-9A-Fa-f]{32})"),
}


def parse_dump(lines):
    """Return (observed fields, [tpc blocks]), raising ValueError on a shape
    the gate cannot reason about."""
    observed = {}
    for line in lines:
        m = RAW_RES["engine_group"].search(line)
        if m:
            observed.update(engine_group=int(m.group(1)), qid=int(m.group(2)), arc_cpu=int(m.group(3)),
                            target_value=int(m.group(4)), cmpt_group=int(m.group(5)))
        m = RAW_RES["cb"].search(line)
        if m:
            observed.update(cb_va=int(m.group(1), 16), cb_bytes=int(m.group(2)),
                            recipe_base=int(m.group(3), 16), recipe_base_index=int(m.group(4)),
                            addr_offset=int(m.group(5), 16))
        m = RAW_RES["static_desc"].search(line)
        if m:
            observed.update(size=int(m.group(1)), static_addr_offset=int(m.group(2), 16),
                            cpu_index=int(m.group(3)), word0=int(m.group(4), 16))
        m = RAW_RES["cb_md5"].search(line)
        if m:
            observed["cb_md5"] = m.group(1).lower()

    # the two TPC control dumps share one stream, in print order
    desc = [line for line in lines if line.startswith("[gaudi-desc]")]
    if len(desc) != 2 * TPC_CONTROL_LINES:
        raise ValueError("expected %d [gaudi-desc] lines (two %d-line TPC controls), saw %d"
                         % (2 * TPC_CONTROL_LINES, TPC_CONTROL_LINES, len(desc)))
    blocks = [desc[:TPC_CONTROL_LINES], desc[TPC_CONTROL_LINES:]]
    return observed, blocks


def compare_raw(expected, observed):
    """Every expected field must match, and the recipe base must be the CB VA
    minus the static descriptor's offset (the raw form's invariant)."""
    bad = ["%s: got %r, expected %r" % (k, observed.get(k), v)
           for k, v in expected.items() if observed.get(k) != v]
    if observed.get("static_addr_offset") != observed.get("addr_offset"):
        bad.append("static_desc addr_offset 0x%x != cb addr_offset 0x%x"
                   % (observed.get("static_addr_offset", -1), observed.get("addr_offset", -1)))
    if (observed.get("cb_va", 0) - observed.get("recipe_base", 0)) != observed.get("addr_offset", -1):
        bad.append("cb va - recipe_base != addr_offset")
    return bad


def perturbed_expectations(expected):
    """One-field perturbations the comparison must reject."""
    out = []
    for key, delta in (("engine_group", 1), ("qid", 1), ("arc_cpu", 1), ("target_value", 1),
                       ("cmpt_group", 1), ("cb_bytes", 1), ("recipe_base_index", 1),
                       ("addr_offset", 1), ("size", -1), ("cpu_index", -1),
                       ("word0", 1)):
        p = dict(expected)
        p[key] = p[key] - delta
        out.append((key, p))
    p = dict(expected)
    p["cb_md5"] = "0" + p["cb_md5"][1:] if p["cb_md5"][0] != "0" else "1" + p["cb_md5"][1:]
    out.append(("cb_md5", p))
    return out


def check_mock(lines, errors):
    try:
        observed, blocks = parse_dump(lines)
    except ValueError as exc:
        errors.append("mock dump: %s" % exc)
        return

    for label, block in (("seam-off", blocks[0]), ("seam-on", blocks[1])):
        if hashlib.md5("\n".join(block).encode()).hexdigest() != PINNED_TPC_CONTROL_MD5:
            errors.append("%s TPC control dump does not match the pinned control artifact" % label)
    if blocks[0] != blocks[1]:
        errors.append("the TPC control dump differs between seam off and seam on")

    for bad in compare_raw(EXPECTED_RAW, observed):
        errors.append("mock carrier: " + bad)
    # planted regressions: every one-field perturbation must be rejected
    for key, perturbed in perturbed_expectations(EXPECTED_RAW):
        if not compare_raw(perturbed, observed):
            errors.append("mock carrier: a perturbation of '%s' is ACCEPTED (vacuous gate)" % key)

    joined = "\n".join(lines)
    for needle in ("[H292 RESULT] tpc_off=0 tpc_on=0 raw_on=0 raw_off=-1",
                   "[H292 PASS] mock gate:",
                   "raw dispatch present but GGML_GAUDI_RAW_DISPATCH is off (refused)"):
        if needle not in joined:
            errors.append("mock run is missing %r" % needle)

    # h627: when the run selected GGML_GAUDI_MME_SHAPE=e1, the mock must record
    # the shape and its layout (the mock builds the address-independent packet
    # table with a placeholder core address, so the md5 is not pinned).
    if "mme_shape=e1" in joined:
        for needle in ("mme_shape=e1 launch_bytes=80",
                       "packets=update24@0 nop8@24 alloc12@32 dispatch12@44 "
                       "dbarrier8@56 fence4@64 release12@68",
                       "ring_frame=304"):
            if needle not in joined:
                errors.append("e1 mock dump is missing %r" % needle)


def run_bringup(path):
    try:
        # decode as UTF-8 regardless of the host locale: the rung's markers are
        # ASCII and a non-UTF-8 default (e.g. GBK) would drop the whole capture
        proc = subprocess.run([path, "raw_dispatch"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=120)
    except OSError as exc:
        raise SystemExit("check_ecb_bytes: cannot run '%s': %s" % (path, exc))
    lines = proc.stdout.splitlines() + proc.stderr.splitlines()
    return proc.returncode, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tree", type=Path,
                    default=Path(__file__).resolve().parent.parent,
                    help="ggml-gaudi source dir (default: this tool's parent)")
    ap.add_argument("--bringup", help="gaudi-bringup binary to run the raw_dispatch mock rung")
    ap.add_argument("--log", type=Path, help="replay a captured raw_dispatch log instead of running")
    ap.add_argument("--require-mock", action="store_true",
                    help="exit 1 if the mock gate did not run")
    args = ap.parse_args()

    errors = []
    pins = parse_tree_pins(args.tree)

    if pins["alloc_words"] * 4 != 12 or pins["dispatch_words"] * 4 != 8:
        errors.append("barrier packet widths are not 12 B (alloc) / 8 B (dispatch) "
                      "(alloc %d w, dispatch %d w)" % (pins["alloc_words"], pins["dispatch_words"]))
    header_bytes = 4 * (pins["update_header_words"] + 2)
    dispatch_bytes = 4 * pins["dispatch_ecb_words"]
    if header_bytes + 12 + dispatch_bytes + 8 != PROGRAM_BYTES:
        errors.append("field table derives %d bytes, not %d"
                      % (header_bytes + 12 + dispatch_bytes + 8, PROGRAM_BYTES))

    programs = {
        "tpc": build_program(SCHED_GROUP_TPC_COMPUTE, 25),
        "mme": build_program(SCHED_GROUP_MME_COMPUTE, 5),
    }
    for name in ("tpc", "mme"):
        check_program(name, programs[name], pins, errors)
        check_capture_structure(name, programs[name], header_bytes, errors)
        print("check_ecb_bytes: %s program %d B md5=%s (pinned), capture structure pinned, tree pins agree"
              % (name.upper(), len(programs[name]), md5_hex(programs[name])))

    # h627 — the E1 form (GGML_GAUDI_MME_SHAPE=e1): 80 B of launch in the
    # probe's 304-B frame. This is independent of the C++ encoder and must
    # agree with the tree's ComputeLaunchE1Golden vector.
    e1 = build_e1_program(SCHED_GROUP_MME_COMPUTE)
    check_e1_program(e1, pins, errors)
    print("check_ecb_bytes: E1 program %d B md5=%s, packets %s, frame %d B (tree pins agree)"
          % (len(e1), md5_hex(e1),
             " ".join("%s%d@%d" % (n, sz, off) for n, off, sz in E1_PACKETS), E1_FRAME_BYTES))

    if args.log is not None:
        lines = args.log.read_text(encoding="utf-8", errors="replace").splitlines()
        check_mock(lines, errors)
        print("check_ecb_bytes: mock carrier gate (replayed %s)" % args.log)
    elif args.bringup:
        rc, lines = run_bringup(args.bringup)
        if rc != 0:
            errors.append("gaudi-bringup raw_dispatch exited %d" % rc)
        check_mock(lines, errors)
        print("check_ecb_bytes: mock carrier gate (ran %s raw_dispatch)" % args.bringup)
    else:
        msg = "check_ecb_bytes: mock carrier gate DID NOT RUN (no --bringup/--log)"
        if args.require_mock:
            errors.append(msg)
        else:
            print(msg)

    if errors:
        for err in errors:
            print("check_ecb_bytes: FAIL: " + err, file=sys.stderr)
        print("check_ecb_bytes: %d finding(s)" % len(errors), file=sys.stderr)
        return 1
    print("check_ecb_bytes: OK - both programs and the mock carrier match their pins; "
          "every planted one-byte/one-field regression was rejected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
