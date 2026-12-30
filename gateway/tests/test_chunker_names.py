"""qualified_name ends on a parent cycle. On 2026-12-30 one, from a C++ file compiled twice, filled 129 GB in the
nightly job."""
from graphkv_core.scip_reader import ScipGraph, ScipSymbol

from brain.code.chunker import qualified_name


def _sym(key: str, parent: str | None) -> ScipSymbol:
    return ScipSymbol(key, key, key, "class", "a.cpp", "CPP", 1, 2, 1, "", parent)


def test_qualified_name_ends_on_a_cycle():
    g = ScipGraph("p", "t", symbols={"a": _sym("a", "b"), "b": _sym("b", "a"), "c": _sym("c", "a")})
    assert qualified_name(g, "c") == "b.a.c"


def test_qualified_name_of_a_normal_chain():
    g = ScipGraph("p", "t", symbols={"a": _sym("a", None), "b": _sym("b", "a")})
    assert qualified_name(g, "b") == "a.b"
