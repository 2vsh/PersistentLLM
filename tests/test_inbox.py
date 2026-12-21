import http.client
import json

import pytest

from persistentllm import cli, inbox, storage
from persistentllm import tasks as T
from persistentllm.engine import start_task
from persistentllm.inbox import InboxServer, load_config
from persistentllm.scope import Scope

ORIGIN = "chrome-extension://" + "a" * 32
TOKEN = "test-pairing-token-0123456789abcdef"


def http_call(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, hdrs, data


def auth(extra=None):
    headers = {"Origin": ORIGIN, "X-PersistentLLM-Token": TOKEN}
    headers.update(extra or {})
    return headers


def make_task():
    return start_task("Find fitment for part X", Scope(min_rounds=1).validated(), model="m")


def start(task, token=TOKEN, port=0):
    return InboxServer(tasks=[task], token=token, port=port).start()


def test_config_creates_a_random_token_once_private_to_the_data_folder(isolated_home, monkeypatch):
    first = load_config()
    second = load_config()
    assert first == second
    assert len(first["token"]) >= 32 and first["port"] == inbox.DEFAULT_PORT
    saved = storage.read_json(isolated_home / "extension.json")
    assert saved["token"] == first["token"]
    monkeypatch.setenv("PERSISTENTLLM_HOME", str(isolated_home.parent / "other-home"))
    assert load_config()["token"] != first["token"]


def test_inbox_listens_only_on_loopback_and_checks_origin_token_and_host():
    task = make_task()
    task.add_waiting("https://mustang7g.com/threads/x.1/", "Fitment reports", round=1)
    server = start(task)
    try:
        assert server._httpd.server_address[0] == "127.0.0.1" and server.port != 0
        status, headers, data = http_call(server.port, "GET", "/needs", auth())
        assert status == 200 and json.loads(data)["pages"][0]["url"] == "https://mustang7g.com/threads/x.1/"
        assert headers["access-control-allow-origin"] == ORIGIN

        # Chrome sends no Origin on an extension's GET: allowed with the token, never for POST.
        assert http_call(server.port, "GET", "/needs", {"X-PersistentLLM-Token": TOKEN})[0] == 200
        assert http_call(server.port, "GET", "/needs")[0] == 401
        assert http_call(server.port, "POST", "/capture", {"X-PersistentLLM-Token": TOKEN}, b"{}")[0] == 403
        assert http_call(server.port, "GET", "/needs", {"Origin": "https://evil.example",
                                                         "X-PersistentLLM-Token": TOKEN})[0] == 403
        assert http_call(server.port, "GET", "/needs", {"Origin": "chrome-extension://nope",
                                                         "X-PersistentLLM-Token": TOKEN})[0] == 403
        assert http_call(server.port, "GET", "/needs", {"Origin": ORIGIN})[0] == 401  # no token
        assert http_call(server.port, "GET", "/needs", {"Origin": ORIGIN, "X-PersistentLLM-Token": "wrong"})[0] == 401
        assert http_call(server.port, "GET", "/needs", auth({"Host": "evil.example"}))[0] == 403

        status, headers, _ = http_call(server.port, "OPTIONS", "/capture", {"Origin": ORIGIN})
        assert status == 204 and headers["access-control-allow-origin"] == ORIGIN
        assert "X-PersistentLLM-Token" in headers["access-control-allow-headers"]
        assert http_call(server.port, "OPTIONS", "/capture", {"Origin": "https://evil.example"})[0] == 403
        assert TOKEN not in data.decode()
    finally:
        server.stop()


def test_capture_matches_redirect_trailing_slash_and_tracking_and_returns_next():
    task = make_task()
    task.add_waiting("https://www.mustang7g.com/threads/whipple.123/?utm_source=google", "Forum reports",
                     round=1)
    task.add_waiting("https://lmr.com/item/abc/bumper", "LMR part page", round=1)
    task.add_waiting("https://steeda.com/threads/x.1/", "Steeda redirect", round=1)
    server = start(task)
    try:
        status, _, data = http_call(server.port, "GET", "/needs", auth())
        pages = json.loads(data)["pages"]
        assert [p["url"] for p in pages] == ["https://www.mustang7g.com/threads/whipple.123/?utm_source=google",
                                             "https://lmr.com/item/abc/bumper",
                                             "https://steeda.com/threads/x.1/"]

        body = json.dumps({"url": "http://mustang7g.com/threads/whipple.123#post-9",
                           "title": "Whipple thread", "text": "Long visible post text " * 20}).encode()
        status, _, data = http_call(server.port, "POST", "/capture",
                                    auth({"Content-Type": "application/json"}), body)
        result = json.loads(data)
        assert status == 200 and result["ok"] and result["matched"]
        assert result["page"] == "https://www.mustang7g.com/threads/whipple.123/?utm_source=google"
        assert result["next"] == "https://lmr.com/item/abc/bumper"

        # Redirect that adds a path segment, plus a tracking parameter on the final URL.
        body = json.dumps({"url": "https://steeda.com/threads/x.1/post-1?utm_medium=email&fbclid=z",
                           "title": "Steeda thread", "text": "Post text " * 30}).encode()
        status, _, data = http_call(server.port, "POST", "/capture",
                                    auth({"Content-Type": "application/json"}), body)
        assert status == 200 and json.loads(data)["page"] == "https://steeda.com/threads/x.1/"

        # Already captured pages are no longer on the waiting list.
        status, _, data = http_call(server.port, "GET", "/needs", auth())
        assert [p["url"] for p in json.loads(data)["pages"]] == ["https://lmr.com/item/abc/bumper"]
        assert TOKEN not in data.decode()
    finally:
        server.stop()


def test_capture_rejects_unlisted_skipped_challenge_and_oversized_pages(monkeypatch):
    task = make_task()
    task.add_waiting("https://lmr.com/a", "Needed", round=1)
    skipped, _ = task.add_waiting("https://lmr.com/skip", "Skip me", round=1)
    skipped.status = T.PAGE_SKIPPED
    server = start(task)
    try:
        def post(payload, headers=None):
            return http_call(server.port, "POST", "/capture",
                             auth({"Content-Type": "application/json", **(headers or {})}),
                             json.dumps(payload).encode())

        status, _, data = post({"url": "https://lmr.com/other", "title": "x", "text": "some text"})
        assert status == 404 and "needs-you list" in json.loads(data)["error"]

        status, _, _ = post({"url": "https://lmr.com/skip", "title": "x", "text": "some text"})
        assert status == 404

        status, _, data = post({"url": "https://lmr.com/a", "title": "Just a moment...",
                                "text": "Checking your browser"})
        assert status == 422 and "bot-check" in json.loads(data)["error"]
        body = json.dumps({"url": "https://lmr.com/a", "title": "x", "text": ""}).encode()
        assert http_call(server.port, "POST", "/capture", auth({"Content-Type": "application/json"}),
                         body)[0] == 400

        monkeypatch.setattr(inbox, "MAX_TEXT_CHARS", 50)
        assert post({"url": "https://lmr.com/a", "title": "x", "text": "y" * 51})[0] == 413

        # Oversized Content-Length is refused before reading the body.
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.putrequest("POST", "/capture")
        for key, value in auth().items():
            conn.putheader(key, value)
        conn.putheader("Content-Length", str(inbox.MAX_BODY_BYTES + 1))
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 413
        resp.read()
        conn.close()
    finally:
        server.stop()


def test_drain_saves_the_page_marks_it_arrived_and_is_idempotent(isolated_home):
    task = make_task()
    entry, added = task.add_waiting("https://www.mustang7g.com/threads/x.1/", "Forum reports", round=1)
    assert added
    server = start(task)
    try:
        body = json.dumps({"url": "https://mustang7g.com/threads/x.1/post-1?utm_source=x",
                           "title": "Whipple thread", "text": "Visible thread text " * 20}).encode()
        assert http_call(server.port, "POST", "/capture", auth({"Content-Type": "application/json"}),
                         body)[0] == 200
        delivered = server.drain(task)
        assert len(delivered) == 1 and delivered[0] is entry
        assert entry.status == T.PAGE_ARRIVED and entry.title == "Whipple thread"
        assert entry.final_url == "https://mustang7g.com/threads/x.1/post-1?utm_source=x"
        assert entry.page_id == "page-1"
        saved = task.delivered_page(entry)
        assert "Visible thread text" in saved["text"] and saved["requested_url"] == entry.url
        reloaded = T.load_task(task.id)
        assert reloaded.waiting[0].status == T.PAGE_ARRIVED and reloaded.waiting[0].page_id == "page-1"
        assert "page_arrived" in (task.folder / "log.jsonl").read_text(encoding="utf-8")
        assert TOKEN not in (task.folder / "log.jsonl").read_text(encoding="utf-8")
        assert server.drain(task) == []
    finally:
        server.stop()


def test_cli_needs_lists_and_skips_pages(capsys, isolated_home):
    task = make_task()
    task.add_waiting("https://lmr.com/a", "Need bumper price", error="The site answered 403.", round=1)
    task.add_waiting("https://lmr.com/b", "Need install PDF", round=1)
    task.save()
    cli.main(["needs", task.id])
    out = capsys.readouterr().out
    assert "1. [waiting for you] https://lmr.com/a" in out and "Need bumper price" in out
    assert "blocked: The site answered 403." in out and "2. [waiting for you] https://lmr.com/b" in out

    cli.main(["needs", task.id, "--skip", "2"])
    assert "Skipped: https://lmr.com/b" in capsys.readouterr().out
    reloaded = T.load_task(task.id)
    assert [w.status for w in reloaded.ordered_waiting()] == ["waiting", "skipped"]
    cli.main(["needs", task.id])
    out = capsys.readouterr().out
    assert "[skipped] https://lmr.com/b" in out
    with pytest.raises(SystemExit) as info:
        cli.main(["needs", task.id, "--skip", "9"])
    assert info.value.code == 2
    assert "No page #9" in capsys.readouterr().err


def test_cli_pair_prints_pairing_details(capsys):
    cli.main(["pair"])
    out = capsys.readouterr().out
    config = load_config()
    assert config["token"] in out and f"127.0.0.1:{config['port']}" in out


def test_old_saved_task_without_waiting_list_or_via_still_loads(capsys, isolated_home):
    legacy = {
        "id": "20261220-060018-old-task", "goal": "Legacy task",
        "scope": {"max_hours": 2}, "model": "m", "status": "stopped", "rounds": 1,
        "sources": [{"url": "https://example.com/a", "title": "A", "kind": "html", "ok": True}],
        "items": [], "findings": [], "assessments": [], "gains": [],
    }
    folder = T.tasks_dir() / legacy["id"]
    storage.write_private_json(folder / "task.json", legacy)
    task = T.load_task(legacy["id"])
    assert task.waiting == [] and task.sources[0].via == ""
    assert T.via_label(task.sources[0].via) == "fast reader"
    cli.main(["needs", legacy["id"]])
    assert "No pages need you" in capsys.readouterr().out


def test_needs_list_dedupes_prioritises_and_caps_at_ten():
    task = make_task()
    for i in range(T.MAX_WAITING_PAGES):
        entry, added = task.add_waiting(f"https://lmr.com/item/{i}", f"why {i}", round=1)
        assert added
    overflow, added = task.add_waiting("https://lmr.com/item/overflow", "too many", round=1)
    assert overflow is None and not added
    same, added = task.add_waiting("https://www.lmr.com/item/3/?utm_source=x", "better why", round=2)
    assert not added and same is task.waiting[3] and same.requests == 2 and same.why == "better why"
    assert task.ordered_waiting()[0] is same
    assert len(task.waiting_pages(T.PAGE_WAITING)) == T.MAX_WAITING_PAGES


def send(port, url):
    body = json.dumps({"url": url, "title": "Thread", "text": "Post text " * 30}).encode()
    return http_call(port, "POST", "/capture", auth({"Content-Type": "application/json"}), body)


def test_section_page_does_not_capture_or_skip_pages_under_it():
    task = make_task()
    entry, _ = task.add_waiting("https://lmr.com/products", "Catalog", round=1)
    server = start(task)
    try:
        assert send(server.port, "https://lmr.com/products/bumper")[0] == 404
    finally:
        server.stop()
    entry.status = T.PAGE_SKIPPED
    assert task.find_waiting("https://lmr.com/products/bumper") is None
    assert task.find_waiting("https://www.lmr.com/products/") is entry


@pytest.fixture
def listening(monkeypatch):
    """Run `listen` on a free port; on_wait(port) plays the person on each poll."""
    ports = []

    class Server(InboxServer):
        def __init__(self, **kw):
            super().__init__(**{**kw, "token": TOKEN, "port": 0})

        def start(self):
            super().start()
            ports.append(self.port)
            return self

    monkeypatch.setattr(cli.inbox, "InboxServer", Server)

    def run(task, on_wait):
        monkeypatch.setattr(cli.time, "sleep", lambda _s: on_wait(ports[-1]))
        cli.main(["listen", task.id])
    return run


def test_listen_saves_pages_without_running_the_task(listening, capsys):
    task = make_task()
    task.add_waiting("https://mustang7g.com/threads/x.1/", "Fitment", round=1)
    task.status = T.FINISHED
    task.save()
    listening(task, lambda port: send(port, "https://mustang7g.com/threads/x.1/"))
    saved = T.load_task(task.id)
    assert saved.waiting[0].status == T.PAGE_ARRIVED and saved.requests == 0
    assert "1 page(s) ready to read" in capsys.readouterr().out


def test_listen_does_not_overwrite_a_task_running_elsewhere(listening, capsys):
    task = make_task()
    task.add_waiting("https://mustang7g.com/threads/x.1/", "Fitment", round=1)
    task.save()

    def other_terminal(_port):
        other = T.load_task(task.id)
        other.status, other.rounds = T.RUNNING, 7
        other.save()
    listening(task, other_terminal)
    assert T.load_task(task.id).rounds == 7
    assert "running in another terminal" in capsys.readouterr().out


def test_reopen_keeps_old_report_and_leaves_budget_to_read():
    task = make_task()
    task.add_waiting("https://mustang7g.com/threads/x.1/", "Fitment", round=1)
    task.waiting[0].status = T.PAGE_ARRIVED
    task.status, task.rounds = T.FINISHED, 3
    task.active_seconds, task.requests = task.scope.max_hours * 3600 + 60, task.scope.max_requests
    (task.folder / "report.md").write_text("old report", encoding="utf-8")
    cli._reopen(task)
    assert task.status == T.STOPPED
    assert task.active_seconds < task.scope.max_hours * 3600 and task.requests < task.scope.max_requests
    assert (task.folder / "report-round-3.md").read_text(encoding="utf-8") == "old report"
