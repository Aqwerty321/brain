from brain_eval.bm25 import BM25, tokens


def test_code_tokenisation_and_ranking():
    assert {"validate_token", "validate", "token"} <= set(tokens("def validate_token(x)"))
    assert {"sessionstore", "session", "store"} <= set(tokens("class SessionStore:"))
    bm = BM25(["def validate_token(self, token): ...", "def compute_total(lines): ...", "class SessionStore: pass"])
    assert bm.search("validate the token")[0][0] == 0
    assert bm.search("session store")[0][0] == 2
