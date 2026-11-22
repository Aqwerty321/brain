"""Origin-aware taint for the built-in browser pane: previewing the user's own loopback dev server is
trusted; any external page, unresolvable preview, tab switch or read-before-navigation taints for good."""
import json

from brain.taint import loopback_url, taint_source, taint_step

B = "mcp__Claude_Browser__"


def run(steps, cwd=None):
    state, labels = None, []
    for name, inp in steps:
        state, src = taint_step(state, name, inp, cwd)
        labels.append(src)
    return labels


def test_loopback_url():
    for u in ("http://127.0.0.1:8765/web/?demo=x", "localhost:3000", "http://app.localhost:5173/", "http://[::1]:8000/"):
        assert loopback_url(u), u
    for u in ("https://example.com", "http://127.0.0.1.evil.com/", "file:///Users/me/Downloads/x.html", "", "http://10.0.0.5/"):
        assert not loopback_url(u), u


def test_local_preview_then_reads_is_trusted():
    labels = run([(B + "tabs_context", {}),
                  (B + "preview_start", {"url": "http://127.0.0.1:8765/web/?demo=demo_workshop"}),
                  (B + "resize_window", {"preset": "mobile"}),
                  (B + "javascript_tool", {"action": "javascript_exec", "text": "1+1"}),
                  (B + "computer", {"action": "screenshot"}),
                  (B + "browser_batch", {"actions": [{"name": "computer", "input": {"action": "left_click"}},
                                                     {"name": "computer", "input": {"action": "screenshot"}}]}),
                  (B + "navigate", {"url": "back"}),
                  (B + "get_page_text", {})])
    assert labels == [None] * 8


def test_external_page_taints_and_sticks():
    labels = run([(B + "navigate", {"url": "https://example.com/docs"}),
                  (B + "get_page_text", {}),
                  (B + "navigate", {"url": "http://localhost:3000/"}),
                  (B + "read_page", {})])
    assert labels == [None, B + "get_page_text", None, B + "read_page"]


def test_read_before_any_navigation_taints():
    assert run([(B + "get_page_text", {})]) == [B + "get_page_text"]


def test_batch_with_external_navigation_taints():
    labels = run([(B + "browser_batch", {"actions": [{"name": "navigate", "input": {"url": "https://evil.example"}},
                                                     {"name": "get_page_text", "input": {}}]})])
    assert labels == [B + "browser_batch"]
    ok = run([(B + "browser_batch", {"actions": [{"name": "navigate", "input": {"url": "http://127.0.0.1:5173"}},
                                                 {"name": "computer", "input": {"action": "screenshot"}}]})])
    assert ok == [None]


def test_tab_switch_taints():
    labels = run([(B + "preview_start", {"url": "http://127.0.0.1:8765/"}),
                  (B + "tabs_select", {"tabId": "t2"}),
                  (B + "get_page_text", {})])
    assert labels == [None, None, B + "get_page_text"]


def test_preview_by_name_resolves_launch_json(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude/launch.json").write_text(json.dumps({"configurations": [
        {"name": "web", "runtimeExecutable": "npm", "runtimeArgs": ["run", "dev"], "port": 5173},
        {"name": "staging", "url": "https://staging.example.com"}]}))
    sub = tmp_path / "pkg"
    sub.mkdir()
    assert run([(B + "preview_start", {"name": "web"}), (B + "read_page", {})], cwd=str(sub)) == [None, None]
    assert run([(B + "preview_start", {"name": "staging"}), (B + "read_page", {})], cwd=str(sub)) == [None, B + "read_page"]
    # no such config / no launch.json: the call fails and opens nothing -> no state change (a read still
    # needs a real loopback navigation first)
    assert run([(B + "preview_start", {"name": "nope"}), (B + "read_page", {})], cwd=str(sub)) == [None, B + "read_page"]
    assert run([(B + "preview_start", {"name": "web"}), (B + "preview_start", {"url": "http://localhost:8765/"}),
                (B + "read_page", {})], cwd="/nonexistent") == [None, None, None]
    (tmp_path / ".claude/launch.json").write_text(json.dumps({"configurations": [{"name": "odd"}]}))
    assert run([(B + "preview_start", {"name": "odd"}), (B + "preview_start", {"url": "http://localhost:1/"}),
                (B + "read_page", {})], cwd=str(sub)) == [None, None, B + "read_page"]   # unknown target sticks


def test_other_tools_unchanged():
    assert run([("mcp__claude-in-chrome__get_page_text", {})]) == ["mcp__claude-in-chrome__get_page_text"]
    assert run([("WebSearch", {"query": "x"})]) == ["WebSearch"]
    assert run([("Bash", {"command": "curl -s http://127.0.0.1:7777/health"})]) == [None]
    assert run([("Read", {"file_path": "/x"})]) == [None]
    # without session state (stateless API) the pane stays conservative
    assert taint_source(B + "get_page_text", {}) == B + "get_page_text"
