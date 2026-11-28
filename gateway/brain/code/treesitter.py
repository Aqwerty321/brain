"""Tree-sitter fallback for code no SCIP indexer covers (JS/TS, Go, Java, Ruby, shell, Kotlin, Swift, C#, PHP, Scala,
Lua, and Rust outside a Cargo crate): definitions only (functions, methods, classes/structs/traits) with their line
ranges, signatures and doc comments, plus `contains` edges. No references or calls: tree-sitter has no name resolution,
so "what calls X" stays a SCIP-only answer.

Grammars come from tree-sitter-language-pack, cached under ~/brain/var/treesitter. That pack downloads a missing grammar
the first time it is asked to parse one, so only grammars already in the cache are ever used here: indexing never goes
to the network. (Add one deliberately with tree_sitter_language_pack.download([...]) after configure().)"""
from __future__ import annotations

from pathlib import Path

from graphkv_core.scip_reader import ScipEdge, ScipGraph, ScipSymbol

CACHE = Path.home() / "brain/var/treesitter"
LANG_BY_EXT = {".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".ts": "typescript",
               ".tsx": "tsx", ".go": "go", ".java": "java", ".rb": "ruby", ".rs": "rust", ".sh": "bash", ".kt": "kotlin",
               ".swift": "swift", ".cs": "csharp", ".php": "php", ".scala": "scala", ".lua": "lua"}
KINDS = {"function": "function", "method": "method", "constructor": "method", "class": "class", "struct": "class",
         "interface": "class", "trait": "class", "enum": "class", "impl": "class", "record": "class", "object": "class",
         "module": "module", "namespace": "module"}


def _pack():
    import tree_sitter_language_pack as t
    t.configure(t.PackConfig(cache_dir=str(CACHE)))
    return t


def available() -> set[str]:
    """Grammars already in brain's cache (the only ones this module will use)."""
    try:
        return set(_pack().downloaded_languages())
    except Exception:
        return set()


def graph(root: Path, files: list[str], project: str) -> ScipGraph | None:
    """Definitions in `files` (repo-relative) whose language has a cached grammar; None when there are none."""
    have = available()
    todo = [(f, LANG_BY_EXT[Path(f).suffix.lower()]) for f in files if LANG_BY_EXT.get(Path(f).suffix.lower()) in have]
    if not todo:
        return None
    t = _pack()
    g = ScipGraph(project=project, tool="tree-sitter (tree-sitter-language-pack)")
    edges: dict[tuple[str, str, str], ScipEdge] = {}
    for path, lang in todo:
        try:
            text = (root / path).read_text(errors="replace")
            res = t.process(text, t.ProcessConfig(language=lang, structure=True))
        except Exception:
            continue
        g.files[path] = lang
        _walk(g, edges, project, path, lang, res.structure, None, "")
    g.edges = list(edges.values())
    return g if g.symbols else None


def _walk(g: ScipGraph, edges: dict, project: str, path: str, lang: str, items, parent: str | None, qual: str) -> None:
    """Definitions from tree-sitter-language-pack's structure items (1-based lines; nested items get a parent). A name
    defined twice in one scope (Rust's `struct J` and `impl J`) is one symbol: the first keeps its span, and the
    second's children (the impl's methods) hang under it."""
    for it in items or []:
        kind = KINDS.get(str(getattr(it.kind, "name", it.kind)).split(".")[-1].lower())
        name = it.name or ""
        if not kind or not name:
            _walk(g, edges, project, path, lang, it.children, parent, qual)
            continue
        q = f"{qual}.{name}" if qual else name
        if kind == "function" and parent and g.symbols[parent].kind == "class":
            kind = "method"
        key = f"tree-sitter {lang} {project} . `{path}`/{q}"
        start, end = it.span.start_line + 1, it.span.end_line + 1
        if key not in g.symbols:
            doc = f"```{lang}\n{it.signature or name}\n```\n{it.doc_comment or ''}".rstrip()
            g.symbols[key] = ScipSymbol(key, key, name, kind, path, lang, start, end, start, doc, parent)
            src = parent or f"file:{path}"
            edges.setdefault((src, key, "contains"), ScipEdge(src, key, "contains", path, start, 1))
        _walk(g, edges, project, path, lang, it.children, key, q)
