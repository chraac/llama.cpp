#!/usr/bin/env python3
"""elf_manifest_check.py -- the h227 registration-set drift check.

`kernels/elf_manifest.cmake` is the single source of truth: one row per
compiled TPC ELF. This script parses that manifest and the 11 registration
places and exits non-zero naming every missing / extra / mismatched entry.

    python3 elf_manifest_check.py --kernels ggml/src/ggml-gaudi/kernels \
        [--backend ggml/src/ggml-gaudi] \
        [--builder /path/to/llama-cpp-qnn-builder]

Places:
   1  kernels/CMakeLists.txt list A           (foreach k -> add_custom_target(${k}-elf))
   2  kernels/CMakeLists.txt list B           (foreach k -> GLUE_OBJECTS x86 objcopy)
   3  kernels/glue/entry_points.hpp enum
   4  kernels/glue/entry_points.cpp blob array
   5  kernels/glue/entry_points.cpp kernel_names[]
   6  kernels/glue/entry_points.cpp instantiate switch
   7  kernels/glue/kernel_blobs.h externs
   8  docker-gaudi/build_in_container.sh BUILD_TARGETS      (needs --builder)
   9  env allowlists: ggml-gaudi.cpp reads <-> docker-compose-run.yml
      forwarding (compose half needs --builder); every read knob must be
      forwarded or listed in ENV_UNFORWARDED_OK (elf_manifest.cmake)
   9b dispatch names: every ggml_* literal in gaudi-ops.cpp resolves to a
      manifest ELF base (or DISPATCH_CARD_ONLY)
  10  kernels/CMakeLists.txt sim-target foreach
  11  kernels/spill_budgets.cmake budget rows

Places 3-6 and 10 are cross-tied: the enum id selects blobs[i], names[i] and
the switch case, so a renumbering or a swapped name string is a hard error.

Exit status: 0 = the manifest and every available place agree; 1 = drift;
2 = the checker itself could not run (bad manifest / missing dev files).
"""

import argparse
import os
import re
import sys

FIELDS = ("NAME", "LIST_A", "SIM_GLUE", "GLUE_LOOP", "SIM_TEST",
          "ENUM_ID", "GLUE_NAME", "INSTANTIATE", "ARGS", "BUILD_TARGET")

# build_in_container.sh names some cmake targets for a differently-named
# object source. Keep this list explicit: an unknown target is reported, never
# silently assumed to alias something.
TARGET_ALIASES = {"stream_load_stride": "stream_stride"}

# Names that end in _KERNEL but are not ELF selectors, so the kernel-selector
# rule does not apply: a kernel-NAME filter (CB_DUMP_KERNEL, now forwarded) and
# the launch-stack ELF dir (KERNEL_PATH, classified in ENV_UNFORWARDED_OK). The
# total rule is unaffected; only the selector half consults this set.
ENV_INTERNAL = {"GGML_GAUDI_CB_DUMP_KERNEL", "GGML_GAUDI_KERNEL_PATH"}


class CheckError(Exception):
    pass


class Checker:
    def __init__(self):
        self.errors = []
        self.lines = []

    def ok(self, place, detail):
        token = place.split()[0]
        if any(e.split()[0] == token for e in self.errors):
            return  # the FAIL lines for this place already explain it
        self.lines.append("  OK      %-46s %s" % (place, detail))

    def skip(self, place, why):
        self.lines.append("  SKIPPED %-46s %s" % (place, why))

    def err(self, place, msg):
        self.errors.append("%s: %s" % (place, msg))
        self.lines.append("  FAIL    %-46s %s" % (place, msg))

    def set_diff(self, place, expected, actual):
        for name in sorted(expected - actual):
            self.err(place, "missing entry '%s' (manifest has it, the place "
                            "does not)" % name)
        for name in sorted(actual - expected):
            self.err(place, "extra entry '%s' (the place has it, the "
                            "manifest does not)" % name)


def read(path):
    return open(path, encoding="utf-8", errors="replace").read()


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------
def parse_manifest(path):
    text = read(path)
    m = re.search(r"set\(\s*ELF_MANIFEST_ROWS\b(.*?)\n\)", text, re.S)
    if not m:
        raise CheckError("manifest: set(ELF_MANIFEST_ROWS ...) not found in %s"
                         % path)
    rows = []
    for raw in re.findall(r'"([^"]*)"', m.group(1)):
        fields = raw.split("|")
        if len(fields) != len(FIELDS):
            raise CheckError("manifest: row %r has %d fields, want %d"
                             % (raw, len(fields), len(FIELDS)))
        rows.append(dict(zip(FIELDS, fields)))
    if not rows:
        raise CheckError("manifest: no rows in %s" % path)
    return rows


def check_manifest_self(c, rows):
    place = "manifest"
    seen = set()
    for r in rows:
        n = r["NAME"]
        if n in seen:
            c.err(place, "duplicate row '%s'" % n)
        seen.add(n)
        if r["LIST_A"] not in ("0", "1"):
            c.err(place, "%s: LIST_A=%r is not 0/1" % (n, r["LIST_A"]))
        if r["SIM_GLUE"] not in ("0", "1"):
            c.err(place, "%s: SIM_GLUE=%r is not 0/1" % (n, r["SIM_GLUE"]))
        if r["BUILD_TARGET"] not in ("0", "1"):
            c.err(place, "%s: BUILD_TARGET=%r is not 0/1"
                  % (n, r["BUILD_TARGET"]))
        if r["GLUE_LOOP"] not in ("generic", "unary", "block_r", "-"):
            c.err(place, "%s: GLUE_LOOP=%r is not one of generic/unary/"
                         "block_r/-" % (n, r["GLUE_LOOP"]))
        if r["SIM_GLUE"] == "1":
            if r["GLUE_LOOP"] == "-":
                c.err(place, "%s: SIM_GLUE=1 but GLUE_LOOP is '-'" % n)
            if not r["ENUM_ID"].lstrip("-").isdigit() or int(r["ENUM_ID"]) < 0:
                c.err(place, "%s: glue row has ENUM_ID=%r" % (n, r["ENUM_ID"]))
            if not r["GLUE_NAME"].startswith("ggml_"):
                c.err(place, "%s: glue row has GLUE_NAME=%r"
                      % (n, r["GLUE_NAME"]))
            if not r["INSTANTIATE"]:
                c.err(place, "%s: glue row has no INSTANTIATE" % n)
        else:
            if r["GLUE_LOOP"] != "-" or r["ENUM_ID"] != "-1" \
                    or r["GLUE_NAME"] or r["INSTANTIATE"] or r["ARGS"]:
                c.err(place, "%s: non-glue row carries glue fields "
                             "(GLUE_LOOP=%r ENUM_ID=%r)"
                      % (n, r["GLUE_LOOP"], r["ENUM_ID"]))
    glue = [r for r in rows if r["SIM_GLUE"] == "1"]
    ids = sorted(int(r["ENUM_ID"]) for r in glue)
    if ids != list(range(len(glue))):
        c.err(place, "glue ENUM_IDs are not contiguous 0..%d: %s"
              % (len(glue) - 1, ids))


# --------------------------------------------------------------------------
# CMakeLists.txt
# --------------------------------------------------------------------------
def cmake_foreach_blocks(text):
    """Return [(var, tokens, body)] for every foreach/endforeach block."""
    stack = []
    blocks = []
    for ln in text.splitlines():
        s = ln.strip()
        m = re.match(r"foreach\s*\(\s*(\w+)\s+(.*?)\s*\)\s*$", s)
        if m:
            stack.append({"var": m.group(1), "tokens": m.group(2).split(),
                          "body": []})
            continue
        if re.match(r"endforeach\s*\(.*\)\s*$", s):
            if not stack:
                continue
            b = stack.pop()
            blocks.append((b["var"], b["tokens"], "\n".join(b["body"])))
            continue
        if stack:
            stack[-1]["body"].append(ln)
    return blocks


def find_one(c, place, blocks, pred, what):
    hits = [b for b in blocks if pred(b)]
    if len(hits) != 1:
        c.err(place, "expected exactly one %s foreach, found %d"
              % (what, len(hits)))
        return None
    return hits[0]


def check_cmake(c, rows, cm_path):
    text = read(cm_path)
    blocks = cmake_foreach_blocks(text)

    # place 1: list A
    place = "P1  list A (CMakeLists.txt)"
    b = find_one(c, place, blocks,
                 lambda b: "add_custom_target(${k}-elf" in b[2], "list-A")
    if b:
        expected = {r["NAME"] for r in rows if r["LIST_A"] == "1"}
        c.set_diff(place, expected, set(b[1]))
        c.ok(place, "%d names" % len(b[1]))

    # place 2: list B
    place = "P2  list B (CMakeLists.txt)"
    b = find_one(c, place, blocks,
                 lambda b: "_gaudi2_x86.o" in b[2] and b[0] == "k", "list-B")
    if b:
        expected = {r["NAME"] for r in rows
                    if r["SIM_GLUE"] == "1" and r["GLUE_LOOP"] == "generic"}
        c.set_diff(place, expected, set(b[1]))
        c.ok(place, "%d names" % len(b[1]))

    # the two bespoke glue loops
    place = "P2b unary loop (CMakeLists.txt)"
    b = find_one(c, place, blocks,
                 lambda b: "unary_${u}_gaudi2.o" in b[2], "unary")
    if b:
        expected = {r["NAME"] for r in rows if r["GLUE_LOOP"] == "unary"}
        actual = {"unary_" + u for u in b[1]}
        c.set_diff(place, expected, actual)
        c.ok(place, "%d names" % len(actual))

    place = "P2c block_r loop (CMakeLists.txt)"
    expected = {r["NAME"] for r in rows if r["GLUE_LOOP"] == "block_r"}
    hits = [b for b in blocks if "gemv_f32_r${r}_gaudi2.o" in b[2]]
    if not expected and not hits:
        # the legacy r8/r16 block bodies were retired with the f32 rows override
        c.ok(place, "0 names (retired)")
    else:
        b = find_one(c, place, blocks,
                     lambda b: "gemv_f32_r${r}_gaudi2.o" in b[2], "block-R")
        if b:
            actual = {"gemv_f32_r" + r for r in b[1]}
            c.set_diff(place, expected, actual)
            c.ok(place, "%d names" % len(actual))

    # place 10: the sim-target foreach
    place = "P10 sim-target foreach (CMakeLists.txt)"
    b = find_one(c, place, blocks,
                 lambda b: "add_executable(sim-" in b[2], "sim")
    sim_targets = set(b[1]) if b else set()
    if b:
        expected = {r["SIM_TEST"] for r in rows if r["SIM_TEST"]}
        c.set_diff(place, expected, sim_targets)
        c.ok(place, "%d targets" % len(sim_targets))
    return sim_targets


# --------------------------------------------------------------------------
# glue tables
# --------------------------------------------------------------------------
def brace_block(text, start_idx):
    """Return the text inside the first {...} at or after start_idx."""
    i = text.find("{", start_idx)
    if i < 0:
        raise CheckError("no '{' after offset %d" % start_idx)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    raise CheckError("unbalanced braces")


def strip_c_comments(s):
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    s = re.sub(r"//[^\n]*", " ", s)
    return s


def parse_enum(hpp_path):
    text = read(hpp_path)
    i = text.find("enum ggml_gaudi2_kernel")
    if i < 0:
        raise CheckError("enum ggml_gaudi2_kernel not found in %s" % hpp_path)
    body = brace_block(text, i)
    body = strip_c_comments(body)
    out = []
    for name, num in re.findall(r"(GGML_GAUDI2_KERNEL_\w+)\s*=\s*(\d+)", body):
        if name == "GGML_GAUDI2_KERNEL_COUNT":
            continue
        out.append((name, int(num)))
    return out


def parse_blobs(cpp_text):
    i = cpp_text.find("const blob blobs[")
    if i < 0:
        raise CheckError("blobs[] array not found")
    body = brace_block(cpp_text, i)
    return re.findall(r"_binary___(\w+)_gaudi2_o_start", body)


def parse_names(cpp_text):
    i = cpp_text.find("kernel_names[")
    if i < 0:
        raise CheckError("kernel_names[] not found")
    body = brace_block(cpp_text, i)
    return re.findall(r'"([^"]*)"', body)


def parse_switch(cpp_text):
    """Return {const_name: (function, canonical_args)}."""
    i = cpp_text.find("switch (i)")
    if i < 0:
        raise CheckError("switch (i) not found")
    body = strip_c_comments(brace_block(cpp_text, i))
    out = {}
    pending = []
    for m in re.finditer(r"case\s+(?:ggml::gaudi::glue::)?"
                         r"(GGML_GAUDI2_KERNEL_\w+)\s*:"
                         r"|return\s+([^;]+);", body, re.S):
        if m.group(1):
            pending.append(m.group(1))
            continue
        expr = " ".join(m.group(2).split())
        call = re.match(r"ggml::gaudi::glue::(\w+)\s*\((.*)\)\s*$", expr)
        if not call:
            raise CheckError("unparseable return in switch: %r" % expr)
        fn = call.group(1)
        args = [a.strip() for a in call.group(2).split(",")]
        if len(args) >= 2 and args[0] == "in_defs" and args[1] == "out_defs":
            args = args[2:]
        args = [a.replace("ggml::gaudi::glue::", "").replace(" ", "")
                for a in args]
        args_s = ",".join(args)
        for const in pending:
            if const in out:
                raise CheckError("switch case %s appears twice" % const)
            out[const] = (fn, args_s)
        pending = []
    if pending:
        raise CheckError("case(s) without a return: %s" % pending)
    return out


def check_glue(c, rows, glue_dir):
    place = "P3  enum (entry_points.hpp)"
    enum = parse_enum(os.path.join(glue_dir, "entry_points.hpp"))
    consts = [n for n, _ in enum]
    ids = [v for _, v in enum]
    if len(set(consts)) != len(consts):
        c.err(place, "duplicate enum constant")
    if sorted(ids) != list(range(len(ids))):
        c.err(place, "enum ids are not contiguous 0..%d: %s"
              % (len(ids) - 1, sorted(ids)))
    expected_ids = {int(r["ENUM_ID"]) for r in rows if r["SIM_GLUE"] == "1"}
    if set(ids) != expected_ids:
        c.set_diff(place + " (id set)", expected_ids, set(ids))
    c.ok(place, "%d members" % len(consts))
    const_to_id = dict(enum)

    cpp_path = os.path.join(glue_dir, "entry_points.cpp")
    cpp = read(cpp_path)

    # place 4: blob array, ordered by id
    place = "P4  blob array (entry_points.cpp)"
    blobs = parse_blobs(cpp)
    by_id = {int(r["ENUM_ID"]): r for r in rows if r["SIM_GLUE"] == "1"}
    for i in range(max(len(blobs), len(by_id) + 1)):
        want = by_id.get(i)
        got = blobs[i] if i < len(blobs) else None
        if want is None and got is not None:
            c.err(place, "extra blob '%s' at index %d (no manifest row)"
                  % (got, i))
        elif want is not None and got is None:
            c.err(place, "missing blob at index %d (manifest: '%s')"
                  % (i, want["NAME"]))
        elif want is not None and got != want["NAME"]:
            c.err(place, "index %d is '%s' but manifest says '%s'"
                  % (i, got, want["NAME"]))
    c.ok(place, "%d blobs" % len(blobs))

    # place 5: name table, ordered by id
    place = "P5  kernel_names[] (entry_points.cpp)"
    names = parse_names(cpp)
    for i in range(max(len(names), len(by_id) + 1)):
        want = by_id.get(i)
        got = names[i] if i < len(names) else None
        if want is None and got is not None:
            c.err(place, "extra name '%s' at index %d (no manifest row)"
                  % (got, i))
        elif want is not None and got is None:
            c.err(place, "missing name at index %d (manifest: '%s')"
                  % (i, want["GLUE_NAME"]))
        elif want is not None and got != want["GLUE_NAME"]:
            c.err(place, "index %d is '%s' but manifest says '%s'"
                  % (i, got, want["GLUE_NAME"]))
    c.ok(place, "%d strings" % len(names))

    # place 6: instantiate switch
    place = "P6  instantiate switch (entry_points.cpp)"
    switch = parse_switch(cpp)
    if set(switch) != set(consts):
        c.set_diff(place + " (case set)", set(consts), set(switch))
    for r in rows:
        if r["SIM_GLUE"] != "1":
            continue
        n = int(r["ENUM_ID"])
        const = next((k for k, v in const_to_id.items() if v == n), None)
        if const is None:
            continue
        got_fn, got_args = switch.get(const, ("<no case>", ""))
        if got_fn != r["INSTANTIATE"] or got_args != r["ARGS"]:
            c.err(place, "id %d (%s): switch is %s(%s) but manifest says "
                         "%s(%s)" % (n, r["NAME"], got_fn, got_args,
                                     r["INSTANTIATE"], r["ARGS"]))
    c.ok(place, "%d cases" % len(switch))

    # place 7: kernel_blobs.h externs
    place = "P7  externs (kernel_blobs.h)"
    h = read(os.path.join(glue_dir, "kernel_blobs.h"))
    syms = re.findall(r"_binary___(\w+)_gaudi2_o_(start|end)", h)
    starts = {n for n, k in syms if k == "start"}
    ends = {n for n, k in syms if k == "end"}
    if starts != ends:
        for n in sorted(starts ^ ends):
            c.err(place, "'%s' has only one of _start/_end" % n)
    expected = {r["NAME"] for r in rows if r["SIM_GLUE"] == "1"}
    c.set_diff(place, expected, starts)
    c.ok(place, "%d extern pairs" % len(starts))


# --------------------------------------------------------------------------
# BUILD_TARGETS
# --------------------------------------------------------------------------
def check_build_targets(c, rows, builder):
    place = "P8  BUILD_TARGETS (build_in_container.sh)"
    path = os.path.join(builder, "docker-gaudi", "build_in_container.sh") \
        if builder else None
    if not path or not os.path.isfile(path):
        c.skip(place, "builder repo not given (--builder)")
        return
    text = read(path)
    # BUILD_TARGETS is assembled by several `BUILD_TARGETS="${BUILD_TARGETS}
    # ..."` assignments (the -elf set lives in the largest one); union them.
    assigns = re.findall(r'BUILD_TARGETS="([^"]*)"', text)
    if not assigns:
        c.err(place, "no BUILD_TARGETS=\"...\" assignment found")
        return
    tokens = [t for a in assigns for t in a.split()]
    elf_tokens = [t for t in tokens if t.endswith("-elf")]
    if not elf_tokens:
        c.err(place, "no -elf token in any BUILD_TARGETS assignment")
        return
    actual = set()
    for t in elf_tokens:
        name = t[:-len("-elf")]
        actual.add(TARGET_ALIASES.get(name, name))
    expected = {r["NAME"] for r in rows if r["BUILD_TARGET"] == "1"}
    c.set_diff(place, expected, actual)
    c.ok(place, "%d -elf targets" % len(elf_tokens))


# --------------------------------------------------------------------------
# env allowlists
# --------------------------------------------------------------------------
def collect_env(backend, builder):
    """Return (read_names, forwarded) using the checker's own parsers.

    read_names: every GGML_GAUDI_* identifier in the backend's C/C++ sources.
    forwarded:  every GGML_GAUDI_* key set in docker-compose-run.yml, or None
                when the builder repo was not given.
    """
    read_names = set()
    for root, dirs, files in os.walk(backend):
        dirs[:] = [d for d in dirs if d not in (".git", "build")]
        for fn in files:
            if fn.endswith((".cpp", ".h", ".hpp", ".cc")):
                read_names |= set(re.findall(
                    r"\bGGML_GAUDI_[A-Z0-9_]+\b",
                    read(os.path.join(root, fn))))

    path = os.path.join(builder, "docker-gaudi", "docker-compose-run.yml") \
        if builder else None
    if not path or not os.path.isfile(path):
        return read_names, None
    forwarded = set(re.findall(
        r"^\s*(GGML_GAUDI_[A-Z0-9_]+):\s*\$\{",
        read(path), re.M))
    return read_names, forwarded


def parse_unforwarded_ok(path):
    """Return {name: reason} from set(ENV_UNFORWARDED_OK ...) in the manifest.

    Each row is "NAME | reason" (the reason may contain '|'). This is the
    manifest's truth: a read knob that compose does not forward is allowed
    only if it is listed here with a reason.
    """
    text = read(path)
    m = re.search(r"set\(\s*ENV_UNFORWARDED_OK\b(.*?)\n\)", text, re.S)
    if not m:
        return {}
    body = "\n".join(ln.split("#", 1)[0] for ln in m.group(1).splitlines())
    out = {}
    for raw in re.findall(r'"([^"]*)"', body):
        name, sep, reason = raw.partition("|")
        name = name.strip()
        if not sep or not reason.strip():
            raise CheckError("manifest: ENV_UNFORWARDED_OK row %r is not "
                             "'NAME | reason'" % raw)
        out[name] = reason.strip()
    return out


def check_env(c, backend, builder, manifest_path):
    place = "P9  env allowlists"
    read_names, forwarded = collect_env(backend, builder)
    classified = parse_unforwarded_ok(manifest_path)

    # a classification that names something compose forwards, or that nothing
    # reads, is stale / contradictory: the allowlist would grow silently
    for n in sorted(set(classified) & set(forwarded or ())):
        c.err(place, "classified as unforwarded but compose forwards it: %s"
              % n)
    for n in sorted(set(classified) - read_names):
        c.err(place, "classified but never read (stale entry): %s" % n)

    if forwarded is None:
        c.skip(place + " (compose)", "builder repo not given (--builder)")
    else:
        # a forwarded knob that nothing reads is dead
        for n in sorted(forwarded - read_names):
            c.err(place, "forwarded by compose but never read (dead knob): %s"
                  % n)
        # the graph-shaping claim seams must be settable through the run service
        claim_read = {n for n in read_names
                      if n.startswith("GGML_GAUDI_CLAIM_")}
        for n in sorted(claim_read - forwarded):
            c.err(place, "claim knob read but not forwarded by "
                         "docker-compose-run.yml: %s" % n)
        # kernel-selection knobs must be forwardable (a kernel A/B is worthless
        # if --env silently drops it)
        selectors = {n for n in read_names
                     if n.endswith("_KERNEL")} - ENV_INTERNAL
        for n in sorted(selectors - forwarded):
            c.err(place, "kernel-selector knob read but not forwarded: %s" % n)
        # THE TOTAL RULE: every read knob is forwarded or explicitly classified
        unclassified = read_names - forwarded - set(classified)
        for n in sorted(unclassified):
            c.err(place, "read but neither forwarded by compose nor listed in "
                         "ENV_UNFORWARDED_OK: %s" % n)
        c.ok(place, "%d read / %d forwarded / %d classified / %d unclassified"
             % (len(read_names), len(forwarded), len(classified),
                len(unclassified)))


# --------------------------------------------------------------------------
# dispatch names
# --------------------------------------------------------------------------
# Dispatch names in gaudi-ops.cpp carry a `ggml_` prefix the ELF base name does
# not (gaudi-kernel-loader.cpp strips it before appending `_gaudi2.o`); a few
# literals also spell the `_gaudi2` suffix. A name a card-only rung loads from
# outside this manifest goes in this explicit set.
DISPATCH_CARD_ONLY = set()


def dispatch_base(name):
    if name.startswith("ggml_"):
        name = name[5:]
    if name.endswith("_gaudi2"):
        name = name[:-len("_gaudi2")]
    return name


def check_dispatch_names(c, rows, backend):
    """Tie the dispatch literals in gaudi-ops.cpp to the manifest ELF set.

    This is the id-20 follow-on: kernel_names[] is checked against the manifest
    (P5), but a rename in a dispatch literal in gaudi-ops.cpp would still load
    a nonexistent `<base>_gaudi2.o` and only fail on the card. Env-selected
    names are runtime strings and are not statically checkable.
    """
    place = "P9b dispatch names (gaudi-ops.cpp)"
    path = os.path.join(backend, "gaudi-ops.cpp")
    if not os.path.isfile(path):
        c.skip(place, "gaudi-ops.cpp not found")
        return
    text = strip_c_comments(read(path))
    names = {r["NAME"] for r in rows}
    lits = sorted(set(re.findall(r'"(ggml_[a-z0-9_]+)"', text)))
    bad = [l for l in lits
           if dispatch_base(l) not in names and l not in DISPATCH_CARD_ONLY]
    for l in bad:
        c.err(place, "dispatch literal '%s' has no manifest row (ELF base "
                     "'%s')" % (l, dispatch_base(l)))
    if not bad:
        c.ok(place, "%d dispatch literals resolve" % len(lits))


# --------------------------------------------------------------------------
# sim test coverage
# --------------------------------------------------------------------------
def check_sim_coverage(c, rows, kernels, sim_targets, const_to_id):
    place = "P10b sim coverage (tests/)"
    if not sim_targets:
        c.skip(place, "sim foreach not parsed")
        return
    tests_dir = os.path.join(kernels, "tests")
    referenced = {}  # target -> set(enum ids)
    for t in sim_targets:
        p = os.path.join(tests_dir, t + "_test.cpp")
        if not os.path.isfile(p):
            c.err(place, "tests/%s_test.cpp does not exist" % t)
            referenced[t] = set()
            continue
        consts = set(re.findall(r"\bGGML_GAUDI2_KERNEL_\w+\b", read(p)))
        referenced[t] = {const_to_id[x] for x in consts if x in const_to_id}
    all_ref = set().union(*referenced.values()) if referenced else set()
    for r in rows:
        if r["SIM_GLUE"] != "1":
            continue
        n = int(r["ENUM_ID"])
        t = r["SIM_TEST"]
        if t:
            if t not in sim_targets:
                c.err(place, "%s claims sim test '%s', which is not a sim "
                             "target" % (r["NAME"], t))
            elif n not in referenced.get(t, set()):
                c.err(place, "%s claims sim test '%s' but tests/%s_test.cpp "
                             "never instantiates id %d"
                      % (r["NAME"], t, t, n))
        elif n in all_ref:
            where = sorted(k for k, v in referenced.items() if n in v)
            c.err(place, "%s has no SIM_TEST but is instantiated by %s"
                  % (r["NAME"], where))
    tested = sum(1 for r in rows if r["SIM_GLUE"] == "1" and r["SIM_TEST"])
    c.ok(place, "%d/%d glue ELFs tested"
         % (tested, sum(1 for r in rows if r["SIM_GLUE"] == "1")))


# --------------------------------------------------------------------------
# spill budgets
# --------------------------------------------------------------------------
def check_spill_budgets(c, rows, kernels):
    place = "P11 spill_budgets.cmake"
    path = os.path.join(kernels, "spill_budgets.cmake")
    if not os.path.isfile(path):
        c.skip(place, "file not found")
        return
    text = read(path)
    m = re.search(r"set\(\s*SPILL_BUDGETS\b(.*?)\n\)", text, re.S)
    if not m:
        c.err(place, "set(SPILL_BUDGETS ...) not found")
        return
    body = "\n".join(ln.split("#", 1)[0] for ln in m.group(1).splitlines())
    objs = []
    for raw in re.findall(r'"([^"]*)"', body):
        toks = raw.split()
        if len(toks) != 4:
            c.err(place, "budget row %r is not 'object VRF VLM SLM'" % raw)
            continue
        objs.append(toks[0])
    names = {r["NAME"] for r in rows}
    for o in sorted(set(objs) - names):
        c.err(place, "budget row for unknown object '%s' (no manifest row)" % o)
    c.ok(place, "%d budget rows" % len(objs))


# --------------------------------------------------------------------------
def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernels", required=True,
                    help="ggml/src/ggml-gaudi/kernels")
    ap.add_argument("--manifest", default=None,
                    help="override the manifest path (self-test)")
    ap.add_argument("--backend", default=None,
                    help="ggml/src/ggml-gaudi (default: parent of --kernels)")
    ap.add_argument("--builder", default=os.environ.get("GAUDI_BUILDER_DIR"),
                    help="llama-cpp-qnn-builder root (places 8, 9-compose)")
    a = ap.parse_args(argv)

    kernels = os.path.abspath(a.kernels)
    backend = os.path.abspath(a.backend or os.path.join(kernels, ".."))
    builder = os.path.abspath(a.builder) if a.builder else None

    c = Checker()
    try:
        manifest = os.path.abspath(
            a.manifest or os.path.join(kernels, "elf_manifest.cmake"))
        rows = parse_manifest(manifest)
        check_manifest_self(c, rows)
        check_cmake(c, rows, os.path.join(kernels, "CMakeLists.txt"))
        check_glue(c, rows, os.path.join(kernels, "glue"))
        # recompute the sim targets for the coverage check
        blocks = cmake_foreach_blocks(
            read(os.path.join(kernels, "CMakeLists.txt")))
        sim = next((b[1] for b in blocks
                    if "add_executable(sim-" in b[2]), [])
        check_sim_coverage(c, rows, kernels, set(sim),
                           {n: v for n, v in parse_enum(
                               os.path.join(kernels, "glue",
                                            "entry_points.hpp"))})
        check_build_targets(c, rows, builder)
        check_env(c, backend, builder, manifest)
        check_dispatch_names(c, rows, backend)
        check_spill_budgets(c, rows, kernels)
    except CheckError as e:
        print("elf_manifest_check: %s" % e)
        return 2

    print("== elf manifest drift check ==")
    print("manifest: %s -- %d rows" % (manifest, len(rows)))
    def place_key(line):
        m = re.search(r"\bP(\d+)([a-z]?)\b", line)
        return (int(m.group(1)), m.group(2)) if m else (999, "")
    for ln in sorted(c.lines, key=place_key):
        print(ln)
    if c.errors:
        print("\nFAIL: %d disagreement(s)" % len(c.errors))
        return 1
    print("\nOK: the manifest and every available place agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
