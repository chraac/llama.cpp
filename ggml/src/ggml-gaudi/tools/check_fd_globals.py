#!/usr/bin/env python3
"""h272/D17 gate: file-lifetime fd-keyed containers in ggml-gaudi source.

The backend's device resources are keyed by the hlthunk fd, which is
process-lifetime (the device impl opens it once). A file-lifetime container
keyed by it survives context teardown and hands a re-created context a dead
device VA. Context-scoped state belongs on ggml::gaudi::gaudi_dispatch_state
(gaudi-ops.h); only the per-fd arena itself and a few named debts may remain at
file lifetime.

Scope (h280): `.cpp` files AND headers (`*.h`, which covers `*-inl.h`) in the
scanned directory. A header is where an fd-keyed container is *most* tempting
(`inline std::map<...> g_...;`), and it used to be invisible to this gate.

Rule: flag a `std::map` / `std::unordered_map` / `std::vector` declaration that
is file-lifetime -- namespace scope, or any `static` declaration -- when either
  (a) its key type mentions `int` / `int32_t` (aliases defined with using/
      typedef in the same file are resolved first), or
  (b) its declaration or variable name mentions `fd`.
Pointer-keyed maps (g_repack / g_repack_blk128) therefore stay legal.

An explicit allowlist below names every remaining file-lifetime container and
why it is allowed; it is printed on every run so the debts stay visible. The
allowlist key is (file, variable), never the file alone: an allowlisted debt in
a file must not silence a NEW container in that same file.

This is a source scan, not a C++ parser: cheap, repeatable, review-proof.
Exit 0 clean, 1 on a finding, 2 on a usage error.
"""

import argparse
import re
import sys
from pathlib import Path

CONTAINER_RE = re.compile(r"\bstd::(map|unordered_map|vector)\s*<")
FD_RE = re.compile(r"(?<![A-Za-z0-9])fds?(?![A-Za-z0-9])", re.IGNORECASE)
STATIC_RE = re.compile(r"\bstatic\b")
INT_KEY_RE = re.compile(r"\b(?:int|int32_t)\b")
ALIAS_RE = re.compile(r"\busing\s+([A-Za-z_]\w*)\s*=\s*([^;]+);")
TYPEDEF_RE = re.compile(r"\btypedef\s+([^;]+?)\s+([A-Za-z_]\w*)\s*;")

# (file name, declaring variable name) -> one-line reason. Every remaining
# file-lifetime fd-keyed container is flagged by name on purpose: they are the
# same bug class, deferred not denied. The old (gaudi-scal-stream.cpp, "reg")
# debt was paid in h612 -- the ring/debug registry moved onto the session -- so
# it is dropped here and the caches introduced since (h766 CG, h772 MME stream,
# h838 CS-trace) are named instead. All four are keyed by the hlthunk fd, which
# is process-lifetime (one open), so a stale entry can never be handed to a
# re-created context while that holds; a source fix (move onto the session) is
# still owed.
ALLOWLIST = [
    (("gaudi-hlthunk-session.cpp", "sessions"),
     "deferred debt: never erased; safe only while the device fd is process-lifetime"),
    (("gaudi-hlthunk-session.cpp", "r"),
     "deferred debt (h838): GGML_GAUDI_CS_TRACE live-CS registry; trace records only, filled only while tracing"),
    (("gaudi-scal-stream.cpp", "m"),
     "deferred debt (h766 CG + h772 MME stream): the two per-fd scal caches; freed only at process exit, one scal_init per process"),
]

PREPROCESSOR_RE = re.compile(r"^[ \t]*#[^\n]*", re.MULTILINE)


def blank_preprocessor(text: str) -> str:
    """Blank preprocessor directive lines, preserving offsets and newlines.

    A directive carries no `;`, so without this the leading `#include` lines
    merge with the file's first declaration into one "statement" and
    parse_decl (correctly) rejects a prefix that is not just storage
    qualifiers -- silently hiding a file-scope fd-keyed container written
    directly under the includes. Blanking keeps line numbers intact.
    """
    return PREPROCESSOR_RE.sub(lambda m: " " * len(m.group(0)), text)


def strip_comments(text: str) -> str:
    """Blank out // and /* */ comments, preserving newlines and string bytes."""
    out = []
    i = 0
    n = len(text)
    state = "code"
    while i < n:
        c = text[i]
        if state == "code":
            if c == "/" and i + 1 < n and text[i + 1] == "/":
                out.append("  ")
                i += 2
                state = "line"
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                out.append("  ")
                i += 2
                state = "block"
            elif c == '"':
                out.append(c)
                i += 1
                state = "str"
            elif c == "'":
                out.append(c)
                i += 1
                state = "chr"
            else:
                out.append(c)
                i += 1
        elif state == "line":
            if c == "\n":
                out.append("\n")
                state = "code"
            else:
                out.append(" ")
            i += 1
        elif state == "block":
            if c == "*" and i + 1 < n and text[i + 1] == "/":
                out.append("  ")
                i += 2
                state = "code"
            elif c == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        else:  # str / chr
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if (state == "str" and c == '"') or (state == "chr" and c == "'"):
                state = "code"
            elif c == "\n":
                state = "code"
            i += 1
    return "".join(out)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def scope_kind(header: str) -> str:
    h = header.strip()
    if re.search(r"\bnamespace\b", h):
        return "namespace"
    if re.search(r'\bextern\s+"C"', h):
        return "namespace"
    if re.search(r"\b(?:struct|class|union)\b", h) and not h.endswith(")"):
        return "class"
    if h.endswith(")") or re.search(r"\b(?:if|for|while|switch|catch)\s*\(", h):
        return "function"
    if re.search(r"\b(?:else|do|try)\s*$", h):
        return "function"
    return "block"


def is_scope_header(header: str) -> bool:
    h = header.strip()
    if not h:
        return False
    if re.search(r"\bnamespace\b", h) or re.search(r'\bextern\s+"C"', h):
        return True
    if re.search(r"\b(?:struct|class|union)\b", h) and not h.endswith(")"):
        return True
    if h.endswith(")") or re.search(r"\b(?:if|for|while|switch|catch)\s*\(", h):
        return True
    if re.search(r"\b(?:else|do|try)\s*$", h):
        return True
    return False


def statements(code: str):
    """Return (start offset, scope tuple at statement start, statement text) rows."""
    out = []
    stack = []
    init_depth = 0
    stmt_start = 0
    scope_at_start = ()
    i = 0
    n = len(code)
    while i < n:
        c = code[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == ";":
            if init_depth == 0:
                out.append((stmt_start, scope_at_start, code[stmt_start:i + 1]))
                stmt_start = i + 1
                scope_at_start = tuple(stack)
        elif c == "{":
            if init_depth > 0:
                init_depth += 1
            elif not is_scope_header(code[stmt_start:i]):
                init_depth = 1  # brace initialiser / aggregate; part of the statement
            else:
                stack.append(scope_kind(code[stmt_start:i]))
                stmt_start = i + 1
                scope_at_start = tuple(stack)
        elif c == "}":
            if init_depth > 0:
                init_depth -= 1
            else:
                if stack:
                    stack.pop()
                stmt_start = i + 1
                scope_at_start = tuple(stack)
        i += 1
    return out


def find_close_angle(text: str, start: int) -> int:
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "<":
            depth += 1
        elif text[j] == ">":
            depth -= 1
            if depth == 0:
                return j
    return -1


def split_top_level(s: str):
    parts = []
    depth = 0
    cur = []
    for ch in s:
        if ch in "<([":
            depth += 1
            cur.append(ch)
        elif ch in ">)]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def collect_aliases(code: str):
    aliases = {}
    for m in ALIAS_RE.finditer(code):
        aliases[m.group(1)] = m.group(2).strip()
    for m in TYPEDEF_RE.finditer(code):
        aliases.setdefault(m.group(2), m.group(1).strip())
    return aliases


def resolve_alias(text: str, aliases, depth=0) -> str:
    if depth > 8:
        return text
    return re.sub(r"[A-Za-z_]\w*",
                  lambda m: resolve_alias(aliases[m.group(0)], aliases, depth + 1)
                  if m.group(0) in aliases else m.group(0), text)


def parse_decl(stmt: str):
    """Return (kind, key type, variable name, declaration offset) else None."""
    m = CONTAINER_RE.search(stmt)
    if not m:
        return None
    prefix = stmt[:m.start()]
    if prefix.strip() and not re.fullmatch(
            r"\s*(?:(?:static|const|constexpr|inline|mutable|thread_local|volatile)\s+)*", prefix):
        return None  # container is used inside an expression / parameter list
    angle = find_close_angle(stmt, m.start() + len(m.group(0)) - 1)
    if angle < 0:
        return None
    inner = stmt[m.start() + len(m.group(0)):angle]
    rest = stmt[angle + 1:]
    if rest.lstrip().startswith("::"):
        return None  # std::map<...>::iterator -- a type use, not a container object
    dm = re.match(r"\s*(?:[&*]\s*)*([A-Za-z_]\w*)\s*([;,=\[({])", rest)
    if not dm:
        return None
    if dm.group(2) == "(":
        return None  # function declaration returning a container
    name = dm.group(1)
    key = ""
    if m.group(1) in ("map", "unordered_map"):
        parts = split_top_level(inner)
        if parts:
            key = parts[0]
    return m.group(1), key, name, m.start()


def scan_file(path: Path):
    code = blank_preprocessor(strip_comments(path.read_text(encoding="utf-8", errors="replace")))
    aliases = collect_aliases(code)
    findings = []
    candidates = 0
    for start, scope, stmt in statements(code):
        decl = parse_decl(stmt)
        if decl is None:
            continue
        kind, key, name, off = decl
        line = line_of(code, start + off)
        file_lifetime = STATIC_RE.search(stmt) is not None or all(s == "namespace" for s in scope)
        if not file_lifetime:
            continue
        candidates += 1
        key_int = bool(key) and bool(INT_KEY_RE.search(resolve_alias(key, aliases)))
        name_fd = bool(FD_RE.search(stmt))
        if not (key_int or name_fd):
            continue
        reason = "int-keyed" if key_int else "fd-named"
        findings.append((line, path.name, name, reason, " ".join(stmt.split())))
    return findings, candidates


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path(__file__).resolve().parent.parent,
                    help="ggml-gaudi directory to scan (default: this script's parent)")
    args = ap.parse_args()

    root = args.root
    if not root.is_dir():
        print(f"check_fd_globals: not a directory: {root}", file=sys.stderr)
        return 2
    # h280: headers are in scope too. `*.h` already covers `*-inl.h`; the extra
    # pattern is kept so the intent survives a future glob change. dedupe by
    # resolved path, then sort for a stable report.
    files = sorted({p.resolve() for pat in ("*.cpp", "*.h", "*-inl.h")
                    for p in root.glob(pat)})
    if not files:
        print(f"check_fd_globals: no .cpp/.h files under {root}", file=sys.stderr)
        return 2

    print("check_fd_globals: allowlist (file-lifetime containers, by file:variable)")
    for (fname, var), why in ALLOWLIST:
        print(f"  {fname}: {var} -- {why}")

    total_candidates = 0
    allowed = 0
    violations = []
    for path in files:
        findings, candidates = scan_file(path)
        total_candidates += candidates
        for line, fname, name, reason, decl in findings:
            if any(fname == af and name == av for (af, av), _ in ALLOWLIST):
                allowed += 1
            else:
                violations.append((line, fname, name, reason, decl))

    for line, fname, name, reason, decl in violations:
        print(f"{fname}:{line}: {reason} file-lifetime container '{name}': {decl}")
    if violations:
        print(f"check_fd_globals: FAIL - {len(violations)} violation(s); "
              f"{total_candidates} file-lifetime containers, {allowed} allowlisted",
              file=sys.stderr)
        return 1
    print(f"check_fd_globals: OK - {len(files)} files, {total_candidates} file-lifetime "
          f"containers, {allowed} allowlisted, 0 violations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
