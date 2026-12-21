"""Local inbox for pages you open in your own Chrome.

The Chrome extension (see the `extension/` folder) sends the title, URL and visible text
of pages that are on a task's "needs you" list. This module runs a small HTTP server:

  - listens on 127.0.0.1 only (never other interfaces)
  - requires a random pairing token kept in <data folder>/extension.json (sent in a header,
    never in the URL, and never logged)
  - requires a Chrome-extension Origin (Chrome leaves Origin out of an extension's GET requests,
    so a GET without one is accepted when the token is right)
  - limits the request body and page text size

Captured pages wait in memory until the engine drains them (on the engine's thread), so
the task file is only changed from one thread at a time.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from . import storage
from . import tasks as T
from .fetch import challenge_reason
from .matching import canonical_url, loose_url_match, urls_match

DEFAULT_PORT = 8765
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_TEXT_CHARS = 2_000_000
MAX_TITLE_CHARS = 500
CONFIG_FILE = "extension.json"
ORIGIN_RE = re.compile(r"^chrome-extension://[a-p]{32}$")


# --------------------------------------------------------------------------- pairing config

def config_path():
    return storage.app_dir() / CONFIG_FILE


def load_config() -> dict[str, Any]:
    """Pairing token and port for the extension; created once and kept in the data folder."""
    path = config_path()
    data = storage.read_json(path) or {}
    changed = False
    token = data.get("token")
    if not isinstance(token, str) or len(token) < 24:
        token = secrets.token_urlsafe(32)
        data["token"] = token
        changed = True
    port = data.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not (1024 <= port <= 65535):
        data["port"] = DEFAULT_PORT
        changed = True
    if changed:
        storage.write_private_json(path, data)
    return {"token": data["token"], "port": data["port"]}


# --------------------------------------------------------------------------- server

class _InboxHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR would let a second process bind the same port; don't.
    allow_reuse_address = os.name != "nt"


class InboxServer:
    def __init__(self, tasks: list[T.Task] | None = None, token: str | None = None,
                 port: int | None = None, clock: Callable[[], float] = time.time):
        if token is None or port is None:
            config = load_config()
            if token is None:
                token = config["token"]
            if port is None:
                port = config["port"]
        self.tasks = list(tasks or [])
        self.token = token
        self.requested_port = int(port)
        self.clock = clock
        self.port: int | None = None
        self.lock = threading.RLock()
        self._pending: list[dict[str, Any]] = []
        self._httpd: _InboxHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> "InboxServer":
        if self._httpd is not None:
            return self
        self._httpd = _InboxHTTPServer(("127.0.0.1", self.requested_port), self._handler())
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1},
                                        name="pllm-inbox", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        httpd, thread = self._httpd, self._thread
        self._httpd, self._thread = None, None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:  # noqa: BLE001
                pass
            try:
                httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
        if thread is not None:
            thread.join(timeout=2)

    def __enter__(self) -> "InboxServer":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    # ---------------------------------------------------------------- matching

    def _waiting_entries(self) -> list[tuple[T.Task, T.WaitingPage]]:
        """Waiting pages that haven't been captured yet, most useful first."""
        with self.lock:
            pending = {(p["task_id"], p["key"]) for p in self._pending}
            out: list[tuple[T.Task, T.WaitingPage]] = []
            for task in list(self.tasks):
                skipped = task.external_skips()
                for w in task.ordered_waiting():
                    if w.status != T.PAGE_WAITING or (task.id, canonical_url(w.url)) in pending:
                        continue
                    if any(urls_match(w.url, u) for u in skipped):
                        continue
                    out.append((task, w))
            return out

    def _match_waiting(self, url: str) -> tuple[T.Task, T.WaitingPage] | None:
        entries = self._waiting_entries()
        key = canonical_url(url)
        for task, w in entries:
            if canonical_url(w.url) == key:
                return task, w
        loose = [(task, w) for task, w in entries if loose_url_match(url, w.url)]
        return loose[0] if len(loose) == 1 else None

    def _next_for(self, task: T.Task) -> str:
        entries = self._waiting_entries()
        for t, w in entries:
            if t.id == task.id:
                return w.url
        return ""

    def needs_payload(self) -> dict[str, Any]:
        entries = self._waiting_entries()
        return {"ok": True, "pages": [{"task": task.id, "url": w.url, "why": w.why}
                                      for task, w in entries]}

    # ---------------------------------------------------------------- capture / drain

    def _capture(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        url = str(payload.get("url") or "").strip()
        title = str(payload.get("title") or "").strip()[:MAX_TITLE_CHARS]
        text = payload.get("text")
        if not isinstance(text, str):
            return 400, {"ok": False, "error": "text is required."}
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return 400, {"ok": False, "error": "url must be an http(s) address."}
        if not text.strip():
            return 400, {"ok": False, "error": "The page had no visible text."}
        if len(text) > MAX_TEXT_CHARS:
            return 413, {"ok": False, "error": "The page text is too large."}
        if challenge_reason(title, text):
            return 422, {"ok": False, "error": "This still looks like a bot-check page. Pass the check "
                                               "first, then press the shortcut again."}
        with self.lock:
            match = self._match_waiting(url)
            if match is None:
                return 404, {"ok": False, "error": "This page isn't on the needs-you list."}
            task, entry = match
            key = canonical_url(entry.url)
            self._pending = [p for p in self._pending
                             if not (p["task_id"] == task.id and p["key"] == key)]
            self._pending.append({"task_id": task.id, "key": key, "waiting_url": entry.url,
                                  "url": url, "title": title,
                                  "text": text, "received_at": self.clock()})
            nxt = self._next_for(task)
        return 200, {"ok": True, "matched": True, "task": task.id, "page": entry.url, "next": nxt}

    @staticmethod
    def _find_entry(task: T.Task, payload: dict[str, Any]) -> T.WaitingPage | None:
        url = payload.get("url", "")
        waiting_url = payload.get("waiting_url", "")
        key = canonical_url(url)
        waiting_key = canonical_url(waiting_url)
        candidates = [w for w in task.waiting if w.status in (T.PAGE_WAITING, T.PAGE_ARRIVED)]
        for w in candidates:
            if w.url == waiting_url or canonical_url(w.url) in (key, waiting_key):
                return w
        loose = [w for w in candidates if loose_url_match(url, w.url)]
        return loose[0] if len(loose) == 1 else None

    def drain(self, task: T.Task) -> list[T.WaitingPage]:
        """Save captured pages onto the task and mark them arrived. Called on the engine thread."""
        with self.lock:
            items = [p for p in self._pending if p["task_id"] == task.id]
            self._pending = [p for p in self._pending if p["task_id"] != task.id]
            delivered: list[T.WaitingPage] = []
            for payload in items:
                entry = self._find_entry(task, payload)
                if entry is None:
                    continue
                page_id = task.next_page_id()
                record = {"url": payload["url"], "requested_url": entry.url, "title": payload["title"],
                          "text": payload["text"], "received_at": payload["received_at"]}
                storage.write_private_json(task.folder / "pages" / f"{page_id}.json", record)
                entry.page_id = page_id
                entry.final_url = payload["url"]
                entry.title = payload["title"]
                entry.delivered_at = payload["received_at"]
                entry.status = T.PAGE_ARRIVED
                task.save()
                task.log("page_arrived", url=entry.url, final_url=payload["url"],
                         title=payload["title"], chars=len(payload["text"]))
                delivered.append(entry)
            return delivered

    # ---------------------------------------------------------------- HTTP

    def _origin_ok(self, origin: str) -> bool:
        return bool(ORIGIN_RE.match(origin or ""))

    @staticmethod
    def _host_ok(host: str) -> bool:
        if not host:
            return False
        return host.split(":", 1)[0].strip().lower() == "127.0.0.1"

    def _token_ok(self, provided: str | None) -> bool:
        if not provided:
            return False
        return hmac.compare_digest(provided.encode("utf-8"), self.token.encode("utf-8"))

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:  # never log headers or tokens
                return

            def _reply(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                origin = self.headers.get("Origin", "")
                if server._origin_ok(origin):
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _guard_common(self) -> bool:
                if not server._host_ok(self.headers.get("Host", "")):
                    self._reply(403, {"ok": False, "error": "Forbidden host."})
                    return False
                origin = self.headers.get("Origin", "")
                missing_on_get = not origin and self.command == "GET"
                if not missing_on_get and not server._origin_ok(origin):
                    self._reply(403, {"ok": False, "error": "Forbidden origin."})
                    return False
                if not server._token_ok(self.headers.get("X-PersistentLLM-Token")):
                    self._reply(401, {"ok": False, "error": "Missing or wrong pairing token."})
                    return False
                return True

            def do_OPTIONS(self) -> None:
                origin = self.headers.get("Origin", "")
                if not server._host_ok(self.headers.get("Host", "")) or not server._origin_ok(origin):
                    self._reply(403, {"ok": False, "error": "Forbidden."})
                    return
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-PersistentLLM-Token")
                self.send_header("Access-Control-Max-Age", "600")
                self.send_header("Content-Length", "0")
                self.send_header("Vary", "Origin")
                self.end_headers()

            def do_GET(self) -> None:
                if not self._guard_common():
                    return
                path = urllib.parse.urlsplit(self.path).path
                if path in ("/needs", "/"):
                    self._reply(200, server.needs_payload())
                elif path == "/ping":
                    self._reply(200, {"ok": True})
                else:
                    self._reply(404, {"ok": False, "error": "Not found."})

            def do_POST(self) -> None:
                path = urllib.parse.urlsplit(self.path).path
                if not self._guard_common():
                    return
                if path != "/capture":
                    self._reply(404, {"ok": False, "error": "Not found."})
                    return
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    self._reply(411, {"ok": False, "error": "Content-Length is required."})
                    return
                if length < 0:
                    self._reply(400, {"ok": False, "error": "Bad Content-Length."})
                    return
                if length > MAX_BODY_BYTES:
                    self.close_connection = True
                    self._reply(413, {"ok": False, "error": "Page is too large."})
                    return
                raw = self.rfile.read(length)
                if len(raw) > MAX_BODY_BYTES:
                    self.close_connection = True
                    self._reply(413, {"ok": False, "error": "Page is too large."})
                    return
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self._reply(400, {"ok": False, "error": "Body must be JSON."})
                    return
                if not isinstance(payload, dict):
                    self._reply(400, {"ok": False, "error": "Body must be a JSON object."})
                    return
                status, body = server._capture(payload)
                self._reply(status, body)

            def _not_allowed(self) -> None:
                self._reply(405, {"ok": False, "error": "Method not allowed."})

            do_PUT = do_DELETE = do_PATCH = _not_allowed

        return Handler
