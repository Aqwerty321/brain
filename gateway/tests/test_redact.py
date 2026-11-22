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
