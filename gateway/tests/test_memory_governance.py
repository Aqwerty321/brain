"""Memory governance against a mock Hindsight (httpx.MockTransport) + the real brain DB tables."""
import asyncio
import json

import httpx
import pytest

from brain.db import connect
from brain.memory import Memory


class FakeHindsight:
    def __init__(self):
        self.banks, self.docs, self.calls = set(), {}, []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.method, request.url.path))
        parts = request.url.path.strip("/").split("/")
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        if parts[:3] == ["v1", "default", "banks"] and len(parts) == 4:
            bank = parts[3]
            if request.method == "GET":
                return httpx.Response(200 if bank in self.banks else 404, json={})
            if request.method == "PUT":
                self.banks.add(bank)
                return httpx.Response(200, json={"bank_id": bank})
        if len(parts) >= 5 and parts[4] == "memories" and request.method == "POST" and len(parts) == 5:
            body = json.loads(request.content)
            for it in body["items"]:
                self.docs[it["document_id"]] = it
            return httpx.Response(200, json={"operation_id": "op1"})
        if len(parts) == 6 and parts[4] == "documents" and request.method == "DELETE":
            return httpx.Response(200 if self.docs.pop(parts[5], None) else 404, json={})
        return httpx.Response(404, json={})


@pytest.fixture()
def mem():
    fake = FakeHindsight()
    m = Memory()
    m.http = httpx.AsyncClient(base_url="http://hindsight.test", transport=httpx.MockTransport(fake.handler))
    yield m, fake
    asyncio.run(m.close())
    with connect() as conn:
        conn.execute("DELETE FROM brain.memory_docs WHERE session_id='pytest-gov'")
        conn.execute("DELETE FROM brain.events WHERE session_id='pytest-gov'")


def test_retain_redacts_and_is_provisional_then_reject_deletes(mem):
    m, fake = mem

    async def go():
        r = await m.retain("Decided: use Postgres for memory. DB_PASSWORD=supersecret123 must never be logged.",
                           kind="decision", scope="repo", repo="pytestrepo", source="claude-code", session_id="pytest-gov")
        assert r["stored"] and r["status"] == "provisional" and r["bank"] == "repo-pytestrepo"
        assert "assignment" in r["redacted"]
        stored = fake.docs[r["document_id"]]
        assert "supersecret123" not in stored["content"] and "kind:decision" in stored["tags"]
        pend = await m.pending(50)
        assert any(p[0] == r["document_id"] for p in pend)
        msg = await m.decide(r["document_id"], approve=False, by="pytest")
        assert "deleted" in msg and r["document_id"] not in fake.docs
        st = await m.statuses([r["document_id"]])
        assert st[r["document_id"]] == "rejected"
    asyncio.run(go())


def test_refuses_mostly_secret_and_user_source_is_approved(mem):
    m, _ = mem

    async def go():
        r = await m.retain("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", kind="fact", scope="global",
                           repo=None, source="claude-code", session_id="pytest-gov")
        assert not r["stored"] and "mostly secrets" in r["reason"]
        r2 = await m.retain("The user prefers ruff over black for formatting in all Python repos.", kind="preference",
                            scope="global", repo=None, source="user", session_id="pytest-gov")
        assert r2["stored"] and r2["status"] == "approved" and r2["bank"] == "global"
    asyncio.run(go())


def test_supersede_marks_and_keeps(mem):
    m, fake = mem

    async def go():
        old = await m.retain("Decision: deploy with docker compose on the VPS.", kind="decision", scope="global", repo=None,
                             source="claude-code", session_id="pytest-gov")
        new = await m.retain("Decision: deploy with kamal instead of docker compose.", kind="decision", scope="global", repo=None,
                             source="claude-code", session_id="pytest-gov")
        msg = await m.supersede([old["document_id"]], new["document_id"])
        assert old["document_id"] in msg
        st = await m.statuses([old["document_id"], new["document_id"]])
        assert st[old["document_id"]] == "superseded" and st[new["document_id"]] == "provisional"
        assert old["document_id"] in fake.docs  # kept, not deleted
        again = await m.supersede([old["document_id"]], new["document_id"])
        assert "nothing" in again
    asyncio.run(go())
