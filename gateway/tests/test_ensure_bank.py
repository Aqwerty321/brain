"""Memory.ensure_bank: Hindsight has no GET for a single bank (405), so existence comes from the bank list;
only missing banks are PUT, once."""
import asyncio

import httpx

from brain.memory import Memory


def run(existing):
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if req.method == "GET" and req.url.path == "/v1/default/banks":
            return httpx.Response(200, json={"banks": [{"bank_id": b} for b in existing]})
        if req.method == "GET":
            return httpx.Response(405)
        if req.method == "PUT":
            return httpx.Response(200, json={})
        return httpx.Response(404)

    async def go():
        m = Memory()
        await m.http.aclose()
        m.http = httpx.AsyncClient(base_url="http://hindsight.test", transport=httpx.MockTransport(handler))
        await m.ensure_bank("repo-x")
        await m.ensure_bank("global")
        await m.ensure_bank("global")
        await m.http.aclose()
    asyncio.run(go())
    return calls


def test_existing_bank_is_not_recreated_and_missing_one_is_put_once():
    calls = run(existing=["repo-x"])
    assert calls == [("GET", "/v1/default/banks"), ("PUT", "/v1/default/banks/global")]


def test_all_present_means_one_list_call():
    assert run(existing=["repo-x", "global"]) == [("GET", "/v1/default/banks")]
