"""C/C++ indexing with scip-clang (vendored binary in ~/brain/tools/bin), merged into the repo's Python graph.

- Compilation database: the newest compile_commands.json of a native build in the repo (root or build*/…; wasm /
  emscripten / pyodide builds skipped), plus a synthesized entry for every discovered C/C++ file it doesn't cover
  (clang, the repo's header directories and Python's include dir). Written to brain/var, never into the repo.
- scip-clang 0.4.1 emits no enclosing ranges, so every function and struct would span one line and every call would
  be attributed to its file. Before the graph is read, each such definition gets the range of its brace block
  (comments and string literals skipped; a prototype ending in ';' gets none).
- Forked vendor code: a directory under vendor/ or third_party/ that the repo's own history keeps changing (>= 3
  commits) is first-party work (stratakinesis edits its Box2D fork) and is indexed instead of skipped."""
from __future__ import annotations

import json
import shutil
import subprocess
import sysconfig
from pathlib import Path

from graphkv_core.scip import scip_pb2
from graphkv_core.scip_reader import ROLE_DEFINITION, ScipGraph, parse_symbol, symbol_kind

TOOLS = Path.home() / "brain/tools"
VAR = Path.home() / "brain/var"
C_LANGS = {"c", "cpp"}
VENDOR_DIRS = ("vendor", "third_party")
FORK_MIN_COMMITS = 3
SKIP_BUILDS = ("emscripten", "wasm", "pyodide")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True).stdout


def forked_dirs(root: Path) -> dict[str, int]:
    """vendor/<name> (or third_party/<name>) directories the repo's own history keeps changing: {dir: commits}."""
    if _git(root, "rev-parse", "--is-inside-work-tree").strip() != "true":
        return {}
    out: dict[str, int] = {}
    for top in VENDOR_DIRS:
        base = root / top
        if not base.is_dir():
            continue
        for d in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")):
            rel = f"{top}/{d.name}"
            n = int(_git(root, "rev-list", "--count", "HEAD", "--", rel).strip() or 0)
            if n >= FORK_MIN_COMMITS:
                out[rel] = n
    return out


def find_compdb(root: Path) -> Path | None:
    cands = [root / "compile_commands.json"] + sorted(root.glob("build*/compile_commands.json")) + sorted(
        root.glob("build*/*/compile_commands.json"))
    cands = [p for p in cands if p.is_file() and not any(s in str(p.relative_to(root)).lower() for s in SKIP_BUILDS)]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def compile_entries(root: Path, files: list[str]) -> list[dict]:
    """The native build's entries for discovered files, plus a synthesized entry for every other C/C++ source."""
    want = {str((root / f).resolve()) for f in files}
    entries: list[dict] = []
    db = find_compdb(root)
    if db:
        for e in json.loads(db.read_text()):
            f = e.get("file", "")
            path = str((Path(e.get("directory", root)) / f).resolve()) if not Path(f).is_absolute() else str(Path(f).resolve())
            if path in want:
                entries.append({**e, "file": path})
    covered = {e["file"] for e in entries}
    header_dirs = sorted({str((root / f).parent) for f in files if f.endswith((".h", ".hpp", ".hh"))})
    for d in list(header_dirs):   # include/<lib>/x.h is included as <lib/x.h>
        if Path(d).parent.name == "include":
            header_dirs.append(str(Path(d).parent))
    incs = [f"-I{d}" for d in sorted(set(header_dirs))] + [f"-I{sysconfig.get_paths()['include']}"]
    cc = shutil.which("clang") or "/usr/bin/clang"
    for f in files:
        path = str((root / f).resolve())
        if path in covered or not f.endswith((".c", ".cc", ".cpp", ".cxx")):
            continue
        std = "-std=c11" if f.endswith(".c") else "-std=c++17"
        entries.append({"directory": str(root), "file": path, "arguments": [cc, std, *incs, "-c", path]})
    return entries


def brace_end(lines: list[str], name_line: int, max_lookahead: int = 12, max_span: int = 3000) -> int | None:
    """Last line of the brace block that opens within `max_lookahead` lines of `name_line`; None for a declaration
    (a ';' before any '{'). Comments, string and char literals are skipped."""
    depth, opened, in_block = 0, False, False
    for i in range(name_line - 1, min(len(lines), name_line - 1 + max_span)):
        if not opened and i >= name_line - 1 + max_lookahead:
            return None
        line, j = lines[i], 0
        while j < len(line):
            two = line[j:j + 2]
            if in_block:
                if two == "*/":
                    in_block, j = False, j + 2
                    continue
                j += 1
                continue
            if two == "//":
                break
            if two == "/*":
                in_block, j = True, j + 2
                continue
            ch = line[j]
            if ch in "\"'":
                k = j + 1
                while k < len(line) and line[k] != ch:
                    k += 2 if line[k] == "\\" else 1
                j = k + 1
                continue
            if ch == "{":
                depth, opened = depth + 1, True
            elif ch == "}":
                depth -= 1
                if opened and depth == 0:
                    return i + 1
            elif ch == ";" and not opened:
                return None
            j += 1
    return None


def add_enclosing_ranges(index: scip_pb2.Index, root: Path) -> int:
    """Give function/struct definitions without an enclosing range the range of their brace block. Returns how many."""
    n = 0
    for doc in index.documents:
        try:
            lines = (root / doc.relative_path).read_text(errors="replace").splitlines()
        except OSError:
            continue
        for occ in doc.occurrences:
            if not occ.symbol_roles & ROLE_DEFINITION or len(occ.enclosing_range):
                continue
            parsed = parse_symbol(occ.symbol)
            if parsed is None or symbol_kind(parsed[1])[0] not in ("function", "method", "class"):
                continue
            name_line = occ.range[0] + 1
            end = brace_end(lines, name_line)
            if end and end > name_line:
                occ.enclosing_range.extend([name_line - 1, 0, end - 1, len(lines[end - 1])])
                n += 1
    return n


def run_scip_clang(root: Path, slug: str, files: list[str]) -> tuple[Path, str]:
    """Index the discovered C/C++ files; returns (patched SCIP index, indexer label)."""
    tool = TOOLS / "bin/scip-clang"
    out_dir = VAR / "scip" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = compile_entries(root, files)
    if not entries:
        raise RuntimeError("no C/C++ translation units")
    compdb = out_dir / "compile_commands.json"
    compdb.write_text(json.dumps(entries, indent=1))
    raw = out_dir / "clang.scip"
    raw.unlink(missing_ok=True)
    proc = subprocess.run([str(tool), f"--compdb-path={compdb}", f"--index-output-path={raw}", "-j", "2", "--no-progress-report"],
                          cwd=root, capture_output=True, text=True, timeout=1800)
    if not raw.exists():
        raise RuntimeError(f"scip-clang produced no index: {proc.stderr.strip()[-300:]}")
    index = scip_pb2.Index()
    index.ParseFromString(raw.read_bytes())
    ranged = add_enclosing_ranges(index, root)
    patched = out_dir / "clang.ranged.scip"
    patched.write_bytes(index.SerializeToString())
    version = subprocess.run([str(tool), "--version"], capture_output=True, text=True).stdout.split("\n")[0].strip()
    return patched, f"{version} ({len(entries)} TUs, {ranged} brace ranges)"


def merge_graphs(a: ScipGraph, b: ScipGraph) -> ScipGraph:
    return ScipGraph(project=a.project, tool=f"{a.tool}; {b.tool}", symbols={**a.symbols, **b.symbols},
                     edges=sorted([*a.edges, *b.edges], key=lambda e: (e.kind, e.src, e.dst)), files={**a.files, **b.files})
