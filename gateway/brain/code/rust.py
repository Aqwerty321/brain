"""Rust indexing with rust-analyzer's SCIP output (Homebrew rust-analyzer), one run per Cargo crate or workspace,
merged into the repo's graph. Offline: cargo runs with CARGO_NET_OFFLINE, so a dependency that isn't in the local
registry is simply not resolved (the crate's own code still indexes). rust-analyzer writes paths relative to the crate;
they are rewritten to repo-relative. .rs files outside any crate fall to the tree-sitter fallback."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from graphkv_core.scip import scip_pb2

VAR = Path.home() / "brain/var"


def rust_analyzer() -> str | None:
    brew = Path("/opt/homebrew/bin/rust-analyzer")
    return shutil.which("rust-analyzer") or (str(brew) if brew.exists() else None)


def crate_roots(root: Path, rs_files: list[str]) -> list[str]:
    """Repo-relative dirs holding a Cargo.toml with discovered .rs files under them; a workspace (or any outer crate)
    is indexed once, not again per member."""
    dirs = sorted({str(p.parent.relative_to(root)) for p in root.rglob("Cargo.toml")
                   if not any(part in {"target", "vendor", ".git", "node_modules"} for part in p.relative_to(root).parts)},
                  key=lambda d: (d.count("/"), d))
    chosen: list[str] = []
    for d in dirs:
        prefix = "" if d == "." else d + "/"
        if any(c == "." or d.startswith(c + "/") for c in chosen):
            continue   # inside a crate/workspace already chosen
        if any(f.startswith(prefix) for f in rs_files):
            chosen.append(d)
    return chosen


def run_crate(root: Path, slug: str, crate: str, n: int) -> tuple[Path, str]:
    """Index one crate; returns its SCIP index with repo-relative paths, and the indexer version."""
    exe = rust_analyzer()
    if not exe:
        raise RuntimeError("rust-analyzer not installed")
    out_dir = VAR / "scip" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / f"rust-{n}.scip"
    raw.unlink(missing_ok=True)
    proc = subprocess.run([exe, "scip", ".", "--output", str(raw), "--exclude-vendored-libraries", "--num-threads", "2"],
                          cwd=root / crate, capture_output=True, text=True, timeout=900,
                          env={**os.environ, "CARGO_NET_OFFLINE": "true"})
    if not raw.exists():
        raise RuntimeError(f"rust-analyzer produced no index for {crate}: {proc.stderr.strip()[-300:]}")
    index = scip_pb2.Index()
    index.ParseFromString(raw.read_bytes())
    prefix = "" if crate == "." else crate + "/"
    for d in index.documents:
        d.relative_path = prefix + d.relative_path
    raw.write_bytes(index.SerializeToString())
    version = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.strip()
    return raw, version
