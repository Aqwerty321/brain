"""Index a repository into the `code` schema.

Pipeline: discover files (git: tracked + untracked-not-ignored, minus excludes) -> SCIP index of the
*working tree* (output under ~/brain/var, never inside the repo) -> graphkv_core.scip_reader graph ->
files/symbols upserted with valid_from/valid_to versioning (unchanged rows untouched) -> chunks for
changed files -> structural edges rebuilt (learned edges kept) -> git heat + co-change edges ->
BM25 matrix. Embeddings are added by brain.code.embed once the embedder is locked.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from graphkv_core.scip_reader import ScipGraph, read_graph

from ..db import connect
from .bm25 import BM25Index
from .chunker import Chunk, build_chunks, qualified_name

VAR = Path.home() / "brain/var"
TOOLS = Path.home() / "brain/tools"
STRUCTURAL = ("contains", "calls", "references", "imports", "implements")
DEFAULT_EXCLUDE = ["*.min.js", "*_pb2.py", "*.lock", "*.map"]
# Directory names excluded at ANY depth (vendored/third-party/generated/environment trees).
EXCLUDE_DIRS = {"vendor", "third_party", "node_modules", "build", "dist", ".venv", "venv", ".venvs", "site-packages",
                "__pycache__", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "target", ".next", ".gradle"}
CODE_EXT = {
    ".py": "python", ".pyi": "python", ".ts": "typescript", ".tsx": "typescript", ".js": "javascript",
    ".jsx": "javascript", ".go": "go", ".rs": "rust", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp",
    ".hpp": "cpp", ".java": "java", ".kt": "kotlin", ".rb": "ruby", ".sh": "shell", ".sql": "sql",
    ".mjs": "javascript", ".cjs": "javascript", ".swift": "swift", ".cs": "csharp", ".php": "php", ".scala": "scala", ".lua": "lua",
}
CONFIG_EXT = {".toml", ".yaml", ".yml", ".json", ".cfg", ".ini"}


@dataclass
class IndexReport:
    repo: str
    files: int = 0
    files_changed: int = 0
    files_removed: int = 0
    symbols: int = 0
    chunks_written: int = 0
    edges: int = 0
    cochanged: int = 0
    seconds: dict[str, float] = field(default_factory=dict)


def _git(root: Path, *args: str) -> str:
    """git output for `root` only if root is its own repo toplevel (a plain directory nested inside some
    other repo, like an eval snapshot under ~/brain, must not pick up the outer repo's history)."""
    top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    if not top or Path(top).resolve() != root.resolve():
        return ""
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False).stdout


def repo_slug(root: Path) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", root.name.lower()).strip("-")


def discover_files(root: Path, exclude: list[str], include_dirs: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Code and config files to index. `include_dirs` re-admits directories EXCLUDE_DIRS would skip (a vendored fork
    the repo keeps editing)."""
    if _git(root, "rev-parse", "--is-inside-work-tree").strip() == "true":
        tracked = _git(root, "ls-files", "-z").split("\0")
        untracked = _git(root, "ls-files", "-z", "--others", "--exclude-standard").split("\0")
        candidates = {*tracked, *untracked} - {""}
    else:  # plain directory (e.g. a frozen eval snapshot): walk it, skipping hidden dirs
        candidates = {str(f.relative_to(root)) for f in root.rglob("*")
                      if f.is_file() and not any(part.startswith(".") for part in f.relative_to(root).parts)}
    out = []
    for p in sorted(candidates):
        parts = p.split("/")
        forked = any(p.startswith(d.rstrip("/") + "/") for d in include_dirs)
        if (not forked and any(seg in EXCLUDE_DIRS for seg in parts[:-1])) or any(fnmatch.fnmatch(p, pat) for pat in exclude):
            continue
        ext = Path(p).suffix.lower()
        if ext in CODE_EXT or ext in CONFIG_EXT:
            if (root / p).is_file():
                out.append(p)
    return out


def run_scip_python(root: Path, slug: str, project: str, files: list[str]) -> tuple[Path, str]:
    """Index the discovered Python files with scip-python, one `--target-only` run per top-level
    directory (and per root-level file). pyright ignores .gitignore, so a whole-project run crawls
    vendored/ignored trees (the ~/brain repo produced an EMPTY index that way); target runs analyse
    only what discover_files() kept, while imports still resolve project-wide. Target-relative paths
    are rewritten to repo-relative and the per-target indexes are merged into one SCIP Index."""
    from graphkv_core.scip import scip_pb2
    out = VAR / "scip" / slug / "index.scip"
    part_dir = out.parent / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    tool = TOOLS / "node_modules/.bin/scip-python"
    version = subprocess.run([str(tool), "--version"], capture_output=True, text=True).stdout.strip()
    py = [f for f in files if CODE_EXT.get(Path(f).suffix.lower()) == "python"]
    targets = sorted({f.split("/", 1)[0] if "/" in f else f for f in py})
    merged = scip_pb2.Index()
    seen_docs: set[str] = set()
    errors = []
    for i, target in enumerate(targets):
        part = part_dir / f"part{i}.scip"
        part.unlink(missing_ok=True)
        proc = subprocess.run([str(tool), "index", ".", "--project-name", project, "--target-only", target,
                               "--output", str(part), "--quiet"], cwd=root, capture_output=True, text=True, timeout=3600)
        if not part.exists():
            errors.append(f"{target}: {proc.stderr[-300:]}")
            continue
        idx = scip_pb2.Index()
        idx.ParseFromString(part.read_bytes())
        if not merged.HasField("metadata"):
            merged.metadata.CopyFrom(idx.metadata)
        for d in idx.documents:
            rel = d.relative_path
            if not (root / rel).exists() and (root / target / rel).exists():
                rel = f"{target}/{rel}"
            if rel in seen_docs:
                continue
            seen_docs.add(rel)
            d.relative_path = rel
            merged.documents.append(d)
        merged.external_symbols.extend(idx.external_symbols)
    if not merged.documents:
        raise RuntimeError(f"scip-python produced no documents: {errors[:3]}")
    out.write_bytes(merged.SerializeToString())
    return out, f"scip-python {version} ({len(targets)} targets)"


_FENCE = re.compile(r"^```[a-z]*\n(.*?)\n```\n?(.*)$", re.S)


NO_DOC = "No documentation available."   # scip-clang's placeholder for an uncommented symbol
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|<>~])")


def unescape_markdown(text: str) -> str:
    """Hover docs arrive as Markdown (`transcript\\_taint`, `&lt;`); a query matches the plain text."""
    import html
    return html.unescape(_MD_ESCAPE.sub(r"\1", text))


def split_documentation(doc: str) -> tuple[str | None, str | None]:
    """scip-python hover docs: ```python\\n<decorators+signature>\\n```\\n<docstring> (Markdown-escaped)."""
    if not doc or doc.strip() == NO_DOC:
        return None, None
    m = _FENCE.match(doc)
    if not m:
        return None, unescape_markdown(doc.strip())[:600] or None
    sig_lines = [l for l in m.group(1).splitlines() if not l.lstrip().startswith("@")]
    sig = re.sub(r"\s+", " ", " ".join(sig_lines)).replace("( ", "(").replace(" )", ")").strip()
    body = unescape_markdown(m.group(2).strip())
    if body == NO_DOC:
        body = ""
    first_para = re.split(r"\n\s*\n", body, maxsplit=1)[0] if body else ""
    return sig[:400] or None, (re.sub(r"\s+", " ", first_para).strip()[:600] or None)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def git_heat(root: Path, since: str = "2.years") -> tuple[dict[str, tuple[int, int]], Counter]:
    """{path: (last_commit_ts, touches)} and co-change pair counts from commits touching <= 20 files."""
    log = _git(root, "log", f"--since={since}", "--name-only", "--no-renames", "--format=@@%ct")
    heat: dict[str, tuple[int, int]] = {}
    pairs: Counter = Counter()
    for block in log.split("@@")[1:]:
        lines = [l for l in block.strip().splitlines() if l.strip()]
        if not lines:
            continue
        ts, files = int(lines[0]), sorted(set(lines[1:]))
        for f in files:
            last, n = heat.get(f, (0, 0))
            heat[f] = (max(last, ts), n + 1)
        if 2 <= len(files) <= 20:
            pairs.update(combinations(files, 2))
    return heat, pairs


def index_repo(root: Path, slug: str | None = None, exclude: list[str] | None = None, verbose: bool = True,
               allow_move: bool = False) -> IndexReport:
    root = root.resolve()
    slug = slug or repo_slug(root)
    with connect() as conn:  # never silently re-point an existing slug at a different directory
        row = conn.execute("SELECT root, settings FROM code.repos WHERE slug=%s", (slug,)).fetchone()
    if row and Path(row[0]).resolve() != root and not allow_move:
        raise ValueError(f"slug {slug!r} is registered for {row[0]}, not {root}; pass allow_move=True to move it")
    exclude = exclude if exclude is not None else DEFAULT_EXCLUDE
    rep = IndexReport(slug)
    t0 = time.perf_counter()

    from .clang import forked_dirs
    # a vendored fork the repo keeps editing is first-party code; settings.index_include_dirs overrides the detection
    forks = (row[1] or {}).get("index_include_dirs") if row and row[1] else None
    forks = {d: 0 for d in forks} if forks is not None else forked_dirs(root)
    files = discover_files(root, exclude, tuple(forks))
    texts = {}
    for p in files:
        try:
            texts[p] = (root / p).read_text(errors="replace")
        except OSError:
            continue
    rep.files = len(texts)
    rep.seconds["discover"] = round(time.perf_counter() - t0, 2)

    t = time.perf_counter()
    graph: ScipGraph | None = None
    indexers: dict[str, str] = {}
    if any(CODE_EXT.get(Path(p).suffix.lower()) == "python" for p in texts):
        scip_path, ver = run_scip_python(root, slug, project=slug, files=list(texts))
        indexers["python"] = ver
        keep = set(texts)
        graph = read_graph(scip_path, include=lambda p: p in keep, project=slug)
    c_files = [p for p in texts if CODE_EXT.get(Path(p).suffix.lower()) in ("c", "cpp")]
    if c_files:
        from .clang import merge_graphs, run_scip_clang
        try:
            cpath, cver = run_scip_clang(root, slug, c_files)
            indexers["c/c++"] = cver + (f"; forks: {', '.join(forks)}" if forks else "")
            keep_c = set(texts)
            cgraph = read_graph(cpath, include=lambda p: p in keep_c, project=slug)
            graph = cgraph if graph is None else merge_graphs(graph, cgraph)
        except Exception as e:   # C/C++ is additive: the Python graph still indexes
            indexers["c/c++"] = f"failed: {e}"[:300]
    rs_files = [p for p in texts if p.endswith(".rs")]
    rust_done: set[str] = set()
    if rs_files:
        from .clang import merge_graphs
        from .rust import crate_roots, run_crate, rust_analyzer
        if rust_analyzer():
            crates = []
            for n, crate in enumerate(crate_roots(root, rs_files)):
                try:
                    rpath, rver = run_crate(root, slug, crate, n)
                    keep_r = set(texts)
                    rgraph = read_graph(rpath, include=lambda p: p in keep_r)
                    rust_done |= set(rgraph.files)
                    graph = rgraph if graph is None else merge_graphs(graph, rgraph)
                    crates.append(crate)
                    indexers["rust"] = f"{rver} ({len(crates)} crates: {', '.join(crates)})"
                except Exception as e:   # additive, like C/C++
                    indexers[f"rust:{crate}"] = f"failed: {e}"[:200]
    from .treesitter import LANG_BY_EXT
    rest = [p for p in texts if Path(p).suffix.lower() in LANG_BY_EXT and p not in rust_done]
    if rest:   # no SCIP indexer for these: definitions only, from cached tree-sitter grammars
        from .clang import merge_graphs
        from .treesitter import graph as ts_graph
        try:
            tg = ts_graph(root, rest, slug)
            if tg is not None:
                graph = tg if graph is None else merge_graphs(graph, tg)
                indexers["tree-sitter"] = f"{len(tg.files)} files ({', '.join(sorted(set(tg.files.values())))})"
        except Exception as e:
            indexers["tree-sitter"] = f"failed: {e}"[:200]
    rep.seconds["scip"] = round(time.perf_counter() - t, 2)

    head = _git(root, "rev-parse", "HEAD").strip() or None
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD").strip() or None
    heat, pairs = git_heat(root)

    t = time.perf_counter()
    with connect() as conn, conn.transaction():
        conn.execute(
            """INSERT INTO code.repos (slug, root, head_commit, branch, indexed_at, indexers)
               VALUES (%s,%s,%s,%s,now(),%s)
               ON CONFLICT (slug) DO UPDATE SET root=EXCLUDED.root, head_commit=EXCLUDED.head_commit,
                 branch=EXCLUDED.branch, indexed_at=now(), indexers=EXCLUDED.indexers""",
            (slug, str(root), head, branch, json.dumps(indexers)))
        current = {r[0]: (r[1], r[2]) for r in conn.execute(
            "SELECT path, content_sha256, id FROM code.files WHERE repo=%s AND valid_to IS NULL", (slug,))}
        shas = {p: sha256_text(txt) for p, txt in texts.items()}
        changed = [p for p in texts if current.get(p, (None,))[0] != shas[p]]
        if graph is not None:
            # self-heal: files SCIP defines symbols for but the DB has none (e.g. after a failed index run)
            with_syms = {r[0] for r in conn.execute(
                "SELECT DISTINCT path FROM code.symbols WHERE repo=%s AND valid_to IS NULL", (slug,)).fetchall()}
            defined = {sym.path for sym in graph.symbols.values() if sym.kind in ("function", "method", "class")}
            cs = set(changed)
            changed += [p for p in texts if p in defined and p not in with_syms and p not in cs]
        removed = [p for p in current if p not in texts]
        rep.files_changed, rep.files_removed = len(changed), len(removed)

        close = [current[p][1] for p in changed + removed if p in current]
        if close:
            conn.execute("UPDATE code.files SET valid_to=now() WHERE id = ANY(%s)", (close,))
            conn.execute("UPDATE code.symbols SET valid_to=now() WHERE file_id = ANY(%s) AND valid_to IS NULL", (close,))
            conn.execute("UPDATE code.chunks SET valid_to=now() WHERE file_id = ANY(%s) AND valid_to IS NULL", (close,))

        file_ids: dict[str, int] = {p: current[p][1] for p in texts if p not in changed and p in current}
        for p in changed:
            last, touches = heat.get(p, (0, 0))
            lang = CODE_EXT.get(Path(p).suffix.lower()) or ("config" if Path(p).suffix.lower() in CONFIG_EXT else None)
            fid = conn.execute(
                """INSERT INTO code.files (repo, path, lang, content_sha256, bytes, line_count, git_last_ts, git_touches)
                   VALUES (%s,%s,%s,%s,%s,%s, CASE WHEN %s > 0 THEN to_timestamp(%s) END, %s) RETURNING id""",
                (slug, p, lang, shas[p], len(texts[p].encode()), texts[p].count("\n") + 1, last, last, touches)).fetchone()[0]
            file_ids[p] = fid
        changed_set = set(changed)
        # refresh git heat on unchanged files too (cheap)
        for p in texts:
            if p not in changed_set and p in heat:
                conn.execute("UPDATE code.files SET git_last_ts=to_timestamp(%s), git_touches=%s WHERE id=%s",
                             (heat[p][0], heat[p][1], file_ids[p]))

        if graph is not None:
            sym_rows = []
            for s in graph.symbols.values():
                if s.path not in changed_set or s.kind not in ("function", "method", "class", "variable", "module"):
                    continue
                if s.kind == "variable" and s.parent_key and graph.symbols.get(s.parent_key, None) and graph.symbols[s.parent_key].kind in ("function", "method"):
                    continue  # locals-ish: variables inside function bodies are noise for navigation
                sig, doc = split_documentation(s.documentation)
                lines = texts[s.path].splitlines()
                body = "\n".join(lines[s.start_line - 1 : s.end_line])
                module = s.path.rsplit(".", 1)[0].replace("/", ".")
                sym_rows.append((slug, file_ids[s.path], s.key, s.name, qualified_name(graph, s.key) or s.name, module,
                                 s.kind, s.path, s.start_line, s.end_line, s.name_line, sig, doc, s.parent_key,
                                 sha256_text(body)))
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO code.symbols (repo, file_id, key, name, qualname, module, kind, path, start_line,
                         end_line, name_line, signature, doc, parent_key, body_sha256)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (repo, key) WHERE valid_to IS NULL DO UPDATE SET
                         file_id=EXCLUDED.file_id, name=EXCLUDED.name, qualname=EXCLUDED.qualname, kind=EXCLUDED.kind,
                         path=EXCLUDED.path, start_line=EXCLUDED.start_line, end_line=EXCLUDED.end_line,
                         name_line=EXCLUDED.name_line, signature=EXCLUDED.signature, doc=EXCLUDED.doc,
                         parent_key=EXCLUDED.parent_key, body_sha256=EXCLUDED.body_sha256""",
                    sym_rows)
            rep.symbols = conn.execute("SELECT count(*) FROM code.symbols WHERE repo=%s AND valid_to IS NULL", (slug,)).fetchone()[0]

            # chunks for changed files (SCIP-backed); config files get a single head chunk
            chunks = [c for c in build_chunks(graph, root) if c.path in changed_set]
        else:
            chunks = []
        covered = {c.path for c in chunks}
        for p in changed:
            if p not in covered and (Path(p).suffix.lower() in CONFIG_EXT or CODE_EXT.get(Path(p).suffix.lower())):
                head_lines = texts[p].splitlines()[:60]
                if any(l.strip() for l in head_lines):
                    chunks.append(Chunk(f"file:{p}#0", f"file:{p}", p, 1, len(head_lines), "\n".join([f"# {p}", *head_lines])))
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO code.chunks (repo, file_id, symbol_key, path, start_line, end_line, text, content_sha256)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                [(slug, file_ids[c.path], c.key, c.path, c.start_line, c.end_line, c.text, sha256_text(c.text))
                 for c in chunks if c.path in file_ids])
        rep.chunks_written = len(chunks)

        # structural edges: rebuild from the full graph; learned edges untouched
        if graph is not None:
            conn.execute("DELETE FROM code.edges WHERE repo=%s AND kind = ANY(%s)", (slug, list(STRUCTURAL)))
            with conn.cursor() as cur:
                with cur.copy("COPY code.edges (repo, src, dst, kind, weight, count, path, line) FROM STDIN") as cp:
                    for e in graph.edges:
                        cp.write_row((slug, e.src, e.dst, e.kind, 1.0, e.count, e.path, e.line))
            rep.edges = len(graph.edges)

        # co-change edges between files (normalised by touches), top pairs only
        conn.execute("DELETE FROM code.edges WHERE repo=%s AND kind='cochanged'", (slug,))
        cc = []
        for (a, b), n in pairs.items():
            if n < 2 or a not in texts or b not in texts:
                continue
            w = n / math.sqrt(heat[a][1] * heat[b][1])
            if w >= 0.2:
                cc.append((slug, f"file:{a}", f"file:{b}", "cochanged", round(w, 4), n))
                cc.append((slug, f"file:{b}", f"file:{a}", "cochanged", round(w, 4), n))
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO code.edges (repo, src, dst, kind, weight, count) VALUES (%s,%s,%s,%s,%s,%s)", cc)
        rep.cochanged = len(cc) // 2
    rep.seconds["db"] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    build_bm25(slug)
    rep.seconds["bm25"] = round(time.perf_counter() - t, 2)
    rep.seconds["total"] = round(time.perf_counter() - t0, 2)
    if verbose:
        print(json.dumps(rep.__dict__, indent=1))
    return rep


def bm25_path(slug: str) -> Path:
    """Derived index files are keyed by database AND repo: a rebuild into a scratch DB must never
    overwrite the live index (chunk ids differ between databases)."""
    from ..db import dsn
    db = dsn().rsplit("/", 1)[-1].split("?")[0]
    return VAR / "index" / db / slug / "bm25"


def build_bm25(slug: str) -> BM25Index:
    with connect() as conn:
        rows = conn.execute("SELECT id, text FROM code.chunks WHERE repo=%s AND valid_to IS NULL ORDER BY id", (slug,)).fetchall()
    idx = BM25Index.build([r[1] for r in rows], [str(r[0]) for r in rows])
    idx.save(bm25_path(slug))
    return idx
