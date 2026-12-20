"""Calls to OpenAI's Responses API, paid for by your ChatGPT plan.

Rules for this flow (from OpenAI's docs):
  - Only POST /v1/responses and GET /v1/models.
  - `store: false` and `stream: true` on every inference request.
  - No `system` role messages: use `instructions` instead.
  - Not supported: temperature, top_p, max_output_tokens, metadata, truncation,
    previous_response_id over HTTP, and hosted tools other than web search.
  - Only `response.completed` means success.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import httpx

from . import auth
from .errors import (
    IncompleteResponse, PersistentLLMError, TemporarilyUnavailable, UnsupportedRequest,
    from_api_error,
)

API_BASE = "https://api.openai.com/v1"

# Fields OpenAI rejects in this flow. We strip them so callers can't trip over them.
UNSUPPORTED_FIELDS = {
    "background", "conversation", "max_output_tokens", "max_tool_calls", "metadata", "moderation",
    "multi_agent", "prompt", "prompt_cache_retention", "safety_identifier", "temperature",
    "top_logprobs", "top_p", "truncation", "user", "previous_response_id",
}


@dataclass
class Model:
    slug: str
    display_name: str


@dataclass
class Result:
    text: str
    output: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    response_id: str = ""

    @property
    def function_calls(self) -> list[dict[str, Any]]:
        return [item for item in self.output if item.get("type") == "function_call"]

    @property
    def used_web_search(self) -> bool:
        return any(item.get("type") == "web_search_call" for item in self.output)


def iter_sse(lines: Iterator[str]) -> Iterator[dict[str, Any]]:
    """Parse server-sent events into JSON objects (one per `data:` event)."""
    data_lines: list[str] = []
    event_name = ""
    for raw in lines:
        line = raw.rstrip("\r")
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines, name = [], event_name
                event_name = ""
                if payload.strip() == "[DONE]":
                    return
                try:
                    obj = json.loads(payload)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    obj.setdefault("type", name)
                    yield obj
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    if data_lines:
        try:
            obj = json.loads("\n".join(data_lines))
            if isinstance(obj, dict):
                obj.setdefault("type", event_name)
                yield obj
        except ValueError:
            pass


def collect(events: Iterator[dict[str, Any]], on_text: Callable[[str], Any] | None = None) -> Result:
    """Consume a Responses event stream. Raises unless it ends in `response.completed`."""
    chunks: list[str] = []
    streamed_items: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("type", "")
        if kind == "response.output_item.done":
            item = event.get("item")
            if isinstance(item, dict):
                streamed_items.append(item)
        elif kind == "response.output_text.delta":
            delta = event.get("delta", "")
            chunks.append(delta)
            if on_text:
                on_text(delta)
        elif kind == "response.completed":
            response = event.get("response", {}) or {}
            # Some routes send the finished items only as stream events and leave
            # `output` empty in response.completed, so fall back to what streamed.
            output = response.get("output") or streamed_items
            text = "".join(chunks) or _text_from_output(output)
            return Result(text=text, output=output, usage=response.get("usage", {}) or {},
                          response_id=response.get("id", ""))
        elif kind == "response.failed":
            err = (event.get("response", {}) or {}).get("error") or event.get("error") or {}
            raise from_api_error(None, err.get("code"), err.get("message"), param=err.get("param"))
        elif kind == "response.incomplete":
            details = (event.get("response", {}) or {}).get("incomplete_details") or {}
            raise IncompleteResponse(f"The response was cut off: {details.get('reason', 'unknown reason')}.")
        elif kind == "error":
            err = event.get("error", event) or {}
            raise from_api_error(None, err.get("code"), err.get("message"), param=err.get("param"))
    raise IncompleteResponse("The stream ended before the response completed.")


def _text_from_output(output: list[dict[str, Any]]) -> str:
    parts = []
    for item in output:
        if item.get("type") == "message":
            for content in item.get("content", []) or []:
                if content.get("type") == "output_text":
                    parts.append(content.get("text", ""))
    return "".join(parts)


def _raise_for_status(resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    try:
        body = json.loads(resp.read() or b"{}")
    except ValueError:
        body = {}
    err = body.get("error") if isinstance(body.get("error"), dict) else {}
    code = err.get("code") or (body.get("code") if isinstance(body.get("code"), str) else None)
    message = err.get("message") or body.get("detail")
    raise from_api_error(resp.status_code, code, message,
                         request_id=resp.headers.get("x-request-id"), param=err.get("param"))


class PlanClient:
    """A small client for the ChatGPT-plan route of the Responses API."""

    def __init__(self, http: httpx.Client | None = None, max_retries: int = 3):
        self.http = http or httpx.Client(timeout=httpx.Timeout(30, read=600))
        self.max_retries = max_retries

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> "PlanClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        creds = auth.get_valid_credentials(self.http)
        return {"Authorization": f"Bearer {creds.access_token}"}

    def list_models(self) -> list[Model]:
        resp = self.http.get(f"{API_BASE}/models", headers=self._headers())
        _raise_for_status(resp)
        body = resp.json()
        entries = body.get("models") or body.get("data") or []
        models = []
        for entry in entries:
            if entry.get("visibility", "list") != "list":
                continue
            slug = entry.get("slug") or entry.get("id")
            if slug:
                models.append(Model(slug=slug, display_name=entry.get("display_name") or slug))
        return models

    def respond(self, *, model: str, input: list[dict[str, Any]] | str, instructions: str | None = None,
                tools: list[dict[str, Any]] | None = None, on_text: Callable[[str], Any] | None = None,
                **extra: Any) -> Result:
        """Send one request and wait for the full streamed result.

        Temporary failures are retried with bounded backoff. Usage limits and
        eligibility problems are raised immediately, never retried.
        """
        if isinstance(input, str):
            input = [{"role": "user", "content": input}]
        for item in input:
            if item.get("role") == "system":
                raise UnsupportedRequest("System messages aren't allowed here; pass `instructions` instead.")
        body: dict[str, Any] = {k: v for k, v in extra.items() if k not in UNSUPPORTED_FIELDS}
        body.update({"model": model, "input": input, "store": False, "stream": True})
        if instructions:
            body["instructions"] = instructions
        if tools:
            body["tools"] = tools

        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                with self.http.stream("POST", f"{API_BASE}/responses", json=body,
                                      headers={**self._headers(), "Accept": "text/event-stream"}) as resp:
                    _raise_for_status(resp)
                    return collect(iter_sse(resp.iter_lines()), on_text=on_text)
            except (TemporarilyUnavailable, httpx.TransportError) as exc:
                if attempt >= self.max_retries:
                    if isinstance(exc, PersistentLLMError):
                        raise
                    raise TemporarilyUnavailable(f"Network problem talking to OpenAI: {exc}") from exc
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise AssertionError("unreachable")
