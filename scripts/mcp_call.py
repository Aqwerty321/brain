"""Call a brain MCP tool over the real streamable-HTTP path, as Claude Code does: initialize, then tools/call.
Used by scripts/offline-proof.sh and for self-tests when a session has no brain tools loaded.
usage: ~/brain/.venvs/brain/bin/python ~/brain/scripts/mcp_call.py <tool> '<json args>'"""
import json, os, sys
import httpx

URL = "http://127.0.0.1:7777/mcp"
tok = next(l.split("=", 1)[1].strip() for l in open(os.path.expanduser("~/brain/config/secrets.env")) if l.startswith("BRAIN_TOKEN="))
H = {"X-Brain-Token": tok, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def parse(r: httpx.Response):
    if "text/event-stream" in r.headers.get("content-type", ""):
        msgs = [json.loads(l[5:]) for l in r.text.splitlines() if l.startswith("data:") and l[5:].strip()]
        return msgs[-1] if msgs else {}
    return r.json() if r.content else {}


with httpx.Client(timeout=120) as c:
    r = c.post(URL, headers=H, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "brain-selftest", "version": "0"}}})
    r.raise_for_status()
    init = parse(r)
    sid = r.headers.get("mcp-session-id")
    h = dict(H, **({"mcp-session-id": sid} if sid else {}))
    pv = (init.get("result") or {}).get("protocolVersion")
    if pv:
        h["mcp-protocol-version"] = pv
    c.post(URL, headers=h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    r = c.post(URL, headers=h, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                     "params": {"name": sys.argv[1], "arguments": json.loads(sys.argv[2])}})
    out = parse(r)
    res = out.get("result") or out
    for part in res.get("content", []) if isinstance(res, dict) else []:
        if part.get("type") == "text":
            print(part["text"])
    if not (isinstance(res, dict) and res.get("content")):
        print(json.dumps(out)[:2000])
