"""The LongMemEval eval's scratch banks: unfinished work is cancelled (and waited out) before a bank is deleted, and an
error listing the work is raised, not read as "nothing queued". Mock Hindsight."""
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))   # brain_eval runs from ~/brain/eval
from brain_eval import lme_ku  # noqa: E402


class _Hindsight:
    def __init__(self, list_status: int = 200):
        self.ops = {"op1": "pending", "op2": "processing", "op3": "completed"}
        self.calls: list[str] = []
        self.list_status = list_status

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.calls.append(f"{req.method} {req.url.path}")
        if req.method == "GET" and req.url.path.endswith("/operations"):
            if self.list_status != 200 or int(req.url.params["limit"]) > 100:
                return httpx.Response(422, json={"detail": [{"msg": "Input should be less than or equal to 100"}]})
            st = req.url.params["status"]
            return httpx.Response(200, json={"operations": [{"operation_id": k, "status": v} for k, v in self.ops.items() if v == st]})
        if req.method == "DELETE" and "/operations/" in req.url.path:
            self.ops[req.url.path.rsplit("/", 1)[1]] = "cancelled"
        return httpx.Response(200, json={})


def test_unfinished_work_is_cancelled_before_the_bank_is_deleted(monkeypatch):
    monkeypatch.setattr(lme_ku.time, "sleep", lambda s: None)
    hs = _Hindsight()
    lme_ku.drop_bank(httpx.Client(base_url="http://hs.test", transport=httpx.MockTransport(hs)), "lme-ku-x")
    assert hs.ops == {"op1": "cancelled", "op2": "cancelled", "op3": "completed"}
    assert hs.calls[-1] == "DELETE /v1/default/banks/lme-ku-x"
    assert hs.calls.index("DELETE /v1/default/banks/lme-ku-x/operations/op1") < len(hs.calls) - 1


def test_a_failed_listing_is_an_error_not_an_empty_queue():
    hs = _Hindsight(list_status=422)
    with pytest.raises(httpx.HTTPStatusError):
        lme_ku.drop_bank(httpx.Client(base_url="http://hs.test", transport=httpx.MockTransport(hs)), "lme-ku-x")
    assert "DELETE /v1/default/banks/lme-ku-x" not in hs.calls   # the bank stays until its work is accounted for
