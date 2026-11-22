from brain.code.bm25 import BM25Index
from brain.code.text import tokens


def test_tokens_split_identifiers():
    assert {"validate_token", "validate", "token"} <= set(tokens("def validate_token(x)"))
    assert {"sessionstore", "session", "store"} <= set(tokens("class SessionStore:"))
    assert "self" not in tokens("self.x")


def test_bm25_ranks_and_roundtrips(tmp_path):
    docs = ["def validate_token(self, token): ...", "def compute_total(lines): ...", "class SessionStore: pass", "token token token bucket"]
    idx = BM25Index.build(docs, ["a", "b", "c", "d"])
    assert idx.search("validate the token")[0][0] == "a"
    assert idx.search("session store")[0][0] == "c"
    assert idx.search("nothing matches zzz") == []
    idx.save(tmp_path / "x")
    again = BM25Index.load(tmp_path / "x")
    assert again.search("validate token") == idx.search("validate token")
