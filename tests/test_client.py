import json
import time

import httpx
import pytest

from persistentllm import auth
from persistentllm.client import PlanClient, collect, iter_sse
from persistentllm.errors import (IncompleteResponse, NotEligible, TemporarilyUnavailable,
                                  UnsupportedRequest, UsageLimitReached)


def sse(*events):
    out = []
    for e in events:
        out.append(f"event: {e['type']}")
        out.append("data: " + json.dumps(e))
        out.append("")
    return "\n".join(out) + "\n"


COMPLETED = {"type": "response.completed", "response": {"id": "resp_1", "output": [], "usage": {"total_tokens": 5}}}


def test_iter_sse_parses_events_and_ignores_comments():
    text = ": keepalive\n\n" + sse({"type": "response.output_text.delta", "delta": "Hi"}, COMPLETED)
    events = list(iter_sse(iter(text.split("\n"))))
    assert [e["type"] for e in events] == ["response.output_text.delta", "response.completed"]


def test_collect_joins_text():
    events = [{"type": "response.output_text.delta", "delta": "Hel"},
              {"type": "response.output_text.delta", "delta": "lo"}, COMPLETED]
    seen = []
    result = collect(iter(events), on_text=seen.append)
    assert result.text == "Hello" and seen == ["Hel", "lo"] and result.response_id == "resp_1"


def test_collect_requires_completed():
    with pytest.raises(IncompleteResponse):
        collect(iter([{"type": "response.output_text.delta", "delta": "x"}]))


def test_collect_maps_usage_limit():
    failed = {"type": "response.failed",
              "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}}}
    with pytest.raises(UsageLimitReached):
        collect(iter([failed]))


def test_collect_detects_web_search():
    done = {"type": "response.completed", "response": {"output": [
        {"type": "web_search_call", "status": "completed"},
        {"type": "message", "content": [{"type": "output_text", "text": "News"}]}]}}
    result = collect(iter([done]))
    assert result.used_web_search and result.text == "News"


@pytest.fixture
def signed_in():
    auth.save_credentials(auth.Credentials(client_id="c", access_token="tok", refresh_token="r",
                                           expires_at=time.time() + 3600, scopes=[auth.PLAN_SCOPE]))


def make_client(handler):
    return PlanClient(http=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=2)


def test_respond_sends_required_fields_and_strips_unsupported(signed_in, monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, text=sse({"type": "response.output_text.delta", "delta": "ok"}, COMPLETED),
                              headers={"content-type": "text/event-stream"})

    result = make_client(handler).respond(model="m", input="hi", instructions="be thorough",
                                          temperature=0.2, max_output_tokens=50)
    body = seen["body"]
    assert result.text == "ok"
    assert body["store"] is False and body["stream"] is True
    assert body["instructions"] == "be thorough"
    assert "temperature" not in body and "max_output_tokens" not in body
    assert seen["auth"] == "Bearer tok"


def test_respond_rejects_system_role(signed_in):
    with pytest.raises(UnsupportedRequest):
        make_client(lambda r: httpx.Response(200)).respond(model="m", input=[{"role": "system", "content": "x"}])


def test_usage_limit_is_not_retried(signed_in):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={"error": {"code": "subscription_sharing_usage_limit_exceeded"}})

    with pytest.raises(UsageLimitReached):
        make_client(handler).respond(model="m", input="hi")
    assert len(calls) == 1


def test_temporary_failure_is_retried(signed_in, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, json={"error": {"code": "subscription_sharing_usage_unavailable"}})
        return httpx.Response(200, text=sse(COMPLETED), headers={"content-type": "text/event-stream"})

    make_client(handler).respond(model="m", input="hi")
    assert len(calls) == 3


def test_temporary_failure_gives_up(signed_in, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with pytest.raises(TemporarilyUnavailable):
        make_client(lambda r: httpx.Response(503, json={"detail": "busy"})).respond(model="m", input="hi")


def test_not_eligible(signed_in):
    handler = lambda r: httpx.Response(403, json={"error": {"code": "subscription_sharing_user_not_eligible"}})
    with pytest.raises(NotEligible):
        make_client(handler).respond(model="m", input="hi")


def test_list_models_filters_hidden(signed_in):
    def handler(request):
        return httpx.Response(200, json={"models": [
            {"slug": "a", "display_name": "A", "visibility": "list"},
            {"slug": "b", "display_name": "B", "visibility": "hide"}]})

    models = make_client(handler).list_models()
    assert [m.slug for m in models] == ["a"]


def test_collect_uses_streamed_items_when_completed_output_is_empty():
    item = {"type": "function_call", "call_id": "c1", "name": "record_finding", "arguments": "{}"}
    events = [{"type": "response.output_item.done", "item": item},
              {"type": "response.completed", "response": {"output": []}}]
    result = collect(iter(events))
    assert result.function_calls == [item]
