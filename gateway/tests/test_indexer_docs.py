"""Docstrings arrive from the SCIP indexers as Markdown hover text: brain stores the plain text a query can match, and
drops scip-clang's placeholder for an uncommented symbol."""
from brain.code.indexer import split_documentation, unescape_markdown


def test_markdown_escapes_and_entities_are_undone():
    assert unescape_markdown(r"transcript\_taint reads a &lt;session&gt; \*twice\*") == "transcript_taint reads a <session> *twice*"


def test_signature_and_first_paragraph():
    doc = "```python\n@cache\ndef run(cmd: str) -> bool:\n```\nJudge what `cmd` runs, not words in\nquotes.\n\nSecond paragraph."
    assert split_documentation(doc) == ("def run(cmd: str) -> bool:", "Judge what `cmd` runs, not words in quotes.")


def test_scip_clang_placeholder_is_no_doc():
    assert split_documentation("No documentation available.") == (None, None)
    assert split_documentation("```c\nint f(void)\n```\nNo documentation available.") == ("int f(void)", None)
