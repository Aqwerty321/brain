from brain.redact import mostly_secret, redact


def test_redacts_common_secrets_and_keeps_prose():
    t = ("We decided to rotate keys. OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwx1234 and "
         "postgres://app:hunter2secret@db:5432/x, gh token ghp_abcdefghijklmnopqrstuvwxyz0123456789")
    out, kinds = redact(t)
    assert "sk-proj" not in out and "hunter2secret" not in out and "ghp_" not in out
    assert "We decided to rotate keys." in out
    assert {"assignment", "url_credentials", "github_token"} <= set(kinds)
    assert not mostly_secret(t, out)


def test_mostly_secret_detection():
    t = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    out, kinds = redact(t)
    assert kinds and mostly_secret(t, out)


def test_no_false_positive_on_code_words():
    t = "Use the token bucket algorithm; password hashing goes through argon2 in auth.py"
    out, kinds = redact(t)
    assert out == t and kinds == []


def test_code_that_only_looks_like_a_secret():
    """The commit gate flagged antigravity's System 1 code (2026-12-14): token accounting, tokenizer setup and a DSN
    whose password is filled at runtime are not secrets; literals still are."""
    for line in ["self.total_context_tokens = self.fresh + self.cache_read_tokens",
                 "fresh_input_tokens=sum(s.fresh for s in sims),", "token_budget=token_budget,",
                 'TOKEN_PATH = Path.home() / ".brain" / "token"', '_PATH_TOKEN_RE = re.compile(r"[a-z]+")',
                 "self.tokenizer = AutoTokenizer.from_pretrained(folder)",
                 'return f"postgresql://brain_gateway:{pw}@127.0.0.1:5432/brain"', "url = 'redis://app:$REDIS_PASS@db'"]:
        assert redact(line)[1] == [], line
    for line in ["API_TOKEN=ghx9Qz81kLmP0aaa", 'password = "hunter2hunter2"', "DB_PASSWORD: s3cr3tValue99",
                 "postgresql://user:realpass123@db:5432/x"]:
        assert redact(line)[1], line
