import http.client
import json

import pytest

from persistentllm import storage, tasks as T
from persistentllm.cli import main
from persistentllm.client import Result
from persistentllm.engine import Engine, start_task
from persistentllm.errors import UnsupportedRequest, UsageLimitReached
from persistentllm.fetch import BlockedError, Page
from persistentllm.inbox import InboxServer
from persistentllm.scope import CONFIDENT, DIMINISHING, TIME, Scope, extract_json, interpret


def call(name, **args):
    return {"type": "function_call", "call_id": f"c-{name}-{id(args)}", "name": name,
            "arguments": json.dumps(args)}


def result(*calls, text=""):
    return Result(text=text, output=list(calls))


class FakeClock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class ScriptedModel:
    """Plays a model: each round adds findings; confidence rises; report at the end."""

    def __init__(self, rounds, clock=None, minutes_per_call=1.0, reviews=()):
        self.rounds = list(rounds)
        self.reviews = list(reviews)
        self.requests = []
        self.clock = clock
        self.minutes = minutes_per_call

    def __call__(self, *, model, input, instructions=None, tools=None, **_):
        self.requests.append({"instructions": instructions, "input": list(input) if isinstance(input, list) else input, "tools": tools})
        if self.clock:
            self.clock.t += self.minutes * 60
        if tools is None:  # report
            return Result(text="# Report\n## Answer\nDetailed answer [F1].")
        if "skeptical reviewer" in (instructions or ""):
            if self.reviews:
                return self.reviews.pop(0)
            return result(call("review_verdict", approve=True, reasons=["complete"]))
        step = self.rounds.pop(0) if self.rounds else result(call("finish_round", confidence=0.5, gaps=[],
                                                                summary="idle", done=False))
        if isinstance(step, BaseException):
            raise step
        return step


def finish(conf, done=False, gaps=()):
    return call("finish_round", confidence=conf, gaps=list(gaps), summary=f"conf {conf}", done=done)


def make_task(**scope_kw):
    scope = Scope(**{"min_rounds": 2, **scope_kw}).validated()
    return start_task("Find fitment for part X", scope, model="m")


def test_runs_until_confident_then_writes_report(isolated_home):
    clock = FakeClock()
    model = ScriptedModel([
        result(call("add_work_items", items=[{"text": "OEM options"}, {"text": "Aftermarket options"}]),
               call("record_finding", text="OEM part 123", item="Q1", confidence="high",
                    sources=["https://example.com/a"])),
        result(finish(0.4, gaps=["aftermarket"])),
        result(call("record_finding", text="Aftermarket part 456", item="Q2", confidence="medium"),
               call("close_work_item", id="Q1", status="done"),
               call("close_work_item", id="Q2", status="done"),
               finish(0.95, done=True)),
    ], clock=clock)
    events = []
    task = Engine(make_task(), model, on_event=events.append, sleep=clock.sleep, clock=clock).run()

    assert task.status == T.FINISHED
    assert task.rounds == 2 and len(task.findings) == 2
    assert "confident" in task.stop_reason
    report = (task.folder / "report.md").read_text()
    assert "Detailed answer" in report and "2 rounds" in report
    # first round was told to plan; state is reloadable from disk
    assert "work plan" in model.requests[0]["input"][0]["content"]
    again = T.load_task(task.id)
    assert again.status == T.FINISHED and again.items[0].status == "done"
    assert (task.folder / "log.jsonl").read_text().count("round_end") == 2


def test_tool_results_are_fed_back_in_the_round():
    model = ScriptedModel([
        result(call("record_finding", text="A", confidence="low")),
        result(finish(0.99, done=True)),
        result(finish(0.99, done=True)),
    ])
    Engine(make_task(), model, on_event=lambda _: None).run()
    second = model.requests[1]["input"]
    kinds = [m.get("type") or m.get("role") for m in second]
    assert kinds == ["user", "function_call", "function_call_output"]
    assert second[2]["output"].startswith("Saved F1")


def test_confident_rule_waits_for_min_rounds():
    model = ScriptedModel([result(finish(0.99, done=True))] * 5)
    task = Engine(make_task(min_rounds=3), model, on_event=lambda _: None).run()
    assert task.rounds == 3


def test_diminishing_returns_stops():
    busy = result(*[call("record_finding", text=f"f{n}", confidence="low") for n in range(3)], finish(0.3))
    model = ScriptedModel([busy] + [result(finish(0.3)) for _ in range(20)])
    task = Engine(make_task(stop_rules=[DIMINISHING], stale_rounds=3), model, on_event=lambda _: None).run()
    assert "little new" in task.stop_reason and task.rounds == 4


def test_time_budget_is_a_hard_limit():
    clock = FakeClock()
    model = ScriptedModel([result(call("record_finding", text=f"f{i}", confidence="low"),
                                  call("record_finding", text=f"g{i}", confidence="low"), finish(0.2))
                           for i in range(500)], clock=clock, minutes_per_call=10)
    task = Engine(make_task(stop_rules=[TIME], max_hours=1), model, on_event=lambda _: None,
                  sleep=clock.sleep, clock=clock).run()
    assert "time budget" in task.stop_reason
    assert 3600 <= task.active_seconds < 3600 + 11 * 60


def test_request_budget_is_a_hard_limit():
    model = ScriptedModel([result(call("record_finding", text=f"f{i}", confidence="low"),
                                  call("record_finding", text=f"g{i}", confidence="low"), finish(0.2))
                           for i in range(500)])
    task = Engine(make_task(stop_rules=[TIME], max_requests=7), model, on_event=lambda _: None).run()
    assert "request budget" in task.stop_reason and task.requests <= 8


def test_usage_limit_waits_then_continues_without_counting_wait_time():
    clock = FakeClock()
    model = ScriptedModel([
        result(call("record_finding", text="A", confidence="low"), finish(0.5)),
        UsageLimitReached("limit"),
        result(finish(0.99, done=True)),
    ], clock=clock)
    events = []
    task = Engine(make_task(), model, on_event=events.append, sleep=clock.sleep, clock=clock).run()
    assert task.status == T.FINISHED and task.limit_waits == 1
    assert any("usage limit" in e for e in events)
    assert task.active_seconds < 30 * 60  # the 30-minute wait isn't counted as work


def test_usage_limit_without_waiting_pauses_and_resumes_later():
    model = ScriptedModel([result(finish(0.5)), UsageLimitReached("limit")])
    task = Engine(make_task(), model, on_event=lambda _: None, wait_on_limit=False).run()
    assert task.status == T.WAITING and T.load_task(task.id).status == T.WAITING

    resumed = T.load_task(task.id)
    model2 = ScriptedModel([result(finish(0.99, done=True))])
    done = Engine(resumed, model2, on_event=lambda _: None).run()
    assert done.status == T.FINISHED and done.rounds == 2


def test_ctrl_c_saves_as_stopped():
    model = ScriptedModel([result(finish(0.5)), KeyboardInterrupt()])
    task = make_task()
    with pytest.raises(KeyboardInterrupt):
        Engine(task, model, on_event=lambda _: None).run()
    assert T.load_task(task.id).status == T.STOPPED


def test_web_search_dropped_if_not_allowed():
    responses = [UnsupportedRequest("no web", param="tools"), result(finish(0.99, done=True)),
                 result(finish(0.99, done=True))]
    model = ScriptedModel(responses)
    task = Engine(make_task(), model, on_event=lambda _: None).run()
    assert task.web_search is False
    assert {"type": "web_search"} in model.requests[0]["tools"]
    assert {"type": "web_search"} not in model.requests[1]["tools"]


def test_bad_tool_arguments_are_reported_not_fatal():
    model = ScriptedModel([
        result({"type": "function_call", "call_id": "x", "name": "record_finding", "arguments": "{oops"}),
        result(call("close_work_item", id="Q99", status="done")),
        result(finish(0.99, done=True)), result(finish(0.99, done=True)),
    ])
    Engine(make_task(), model, on_event=lambda _: None).run()
    assert "not valid JSON" in model.requests[1]["input"][-1]["output"]
    assert "no work item" in model.requests[2]["input"][-1]["output"]


def test_duplicate_work_items_are_skipped():
    task = make_task()
    eng = Engine(task, ScriptedModel([]), on_event=lambda _: None)
    eng.execute(call("add_work_items", items=[{"text": "Same"}, {"text": "same"}]), 1)
    assert [i.text for i in task.items] == ["Same"]


# ------------------------------------------------------------------ scope

def test_extract_json_handles_fences_and_chatter():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    assert extract_json("no json") is None


def test_interpret_uses_model_and_overrides_win():
    def respond(**_):
        return Result(text=json.dumps({"stop_rules": ["confident"], "confidence": 0.95, "max_hours": 8,
                                       "depth": "exhaustive", "notes": "Be very sure."}))

    scope = interpret("task", "until you're very sure", {"max_hours": 5, "confidence": None}, respond, "m")
    assert scope.stop_rules == [CONFIDENT] and scope.confidence == 0.95
    assert scope.max_hours == 5 and scope.depth == "exhaustive"
    assert scope.source_text == "until you're very sure"


def test_interpret_falls_back_to_defaults_on_garbage():
    def respond(**_):
        return Result(text="I think a while?")

    scope = interpret("task", "", {}, respond, "m")
    assert scope.stop_rules == [CONFIDENT, DIMINISHING] and scope.max_hours == 3.0


def test_interpret_survives_model_errors_and_bad_values():
    def boom(**_):
        raise UsageLimitReached("limit")

    assert interpret("t", "", {"stop_rules": ["time"]}, boom, "m").stop_rules == [TIME]

    def silly(**_):
        return Result(text='{"confidence": 7, "max_hours": -1, "stop_rules": "nonsense"}')

    s = interpret("t", "", {}, silly, "m")
    assert s.confidence == 0.99 and s.max_hours == 0.05 and s.stop_rules == [CONFIDENT, DIMINISHING]


# ------------------------------------------------------------------ step 3

def test_open_questions_block_confident_stop():
    model = ScriptedModel([
        result(call("add_work_items", items=[{"text": "Unanswered"}]), finish(0.95, done=True)),
        result(finish(0.95, done=True)),
        result(call("close_work_item", id="Q1", status="done"), finish(0.95, done=True)),
    ])
    task = Engine(make_task(min_rounds=1), model, on_event=lambda _: None).run()
    assert task.rounds == 3 and "confident" in task.stop_reason


def test_review_rejection_adds_questions_and_keeps_working():
    reject = result(call("add_work_items", items=[{"text": "Verify absorber retention"}]),
                    call("review_verdict", approve=False, reasons=["absorber unverified"]))
    model = ScriptedModel([
        result(finish(0.95, done=True)),
        result(call("record_finding", text="Absorber retained", item="Q1", confidence="high"),
               call("close_work_item", id="Q1", status="done"), finish(0.96, done=True)),
    ], reviews=[reject])
    events = []
    task = Engine(make_task(min_rounds=1), model, on_event=events.append).run()
    assert task.status == T.FINISHED and task.rounds == 2 and task.reviews == 2
    assert task.items[0].text == "Verify absorber retention"
    assert any("not done yet" in e for e in events)


def test_rejection_without_items_turns_reasons_into_questions():
    reject = result(call("review_verdict", approve=False, reasons=["No forum reports found"]))
    model = ScriptedModel([result(finish(0.95, done=True)),
                           result(call("close_work_item", id="Q1", status="done"), finish(0.95, done=True))],
                          reviews=[reject])
    task = Engine(make_task(min_rounds=1), model, on_event=lambda _: None).run()
    assert task.items[0].text == "No forum reports found" and task.items[0].why == "raised in review"


def test_reviews_are_capped_by_depth():
    reject = lambda: result(call("review_verdict", approve=False, reasons=["more"]))
    rounds = [result(call("close_work_item", id=f"Q{i}", status="done"), finish(0.95, done=True))
              for i in range(0, 10)]
    model = ScriptedModel(rounds, reviews=[reject() for _ in range(10)])
    task = Engine(make_task(min_rounds=1, depth="quick"), model, on_event=lambda _: None).run()
    assert task.reviews == 1 and task.status == T.FINISHED


def test_hard_limits_skip_review():
    model = ScriptedModel([result(call("record_finding", text=f"f{i}", confidence="low"),
                                  call("record_finding", text=f"g{i}", confidence="low"), finish(0.2))
                           for i in range(50)])
    task = Engine(make_task(stop_rules=[TIME], max_requests=5), model, on_event=lambda _: None).run()
    assert task.reviews == 0 and "request budget" in task.stop_reason


class FakeFetcher:
    def __init__(self):
        self.calls = []

    def get(self, url, pages=None):
        from persistentllm.fetch import FetchError, Page
        self.calls.append(url)
        if "bad" in url:
            raise FetchError("The site answered 404.")
        return Page(url=url, title="Install guide", kind="pdf", text="[page 42] heat exchanger mounts here")


def test_fetch_tool_reads_and_registers_sources():
    fake = FakeFetcher()
    model = ScriptedModel([
        result(call("fetch_page", url="https://example.com/guide.pdf", find="heat exchanger"),
               call("fetch_page", url="https://example.com/bad")),
        result(finish(0.99, done=True)), result(finish(0.99, done=True)),
    ])
    task = Engine(make_task(), model, on_event=lambda _: None, fetcher=fake).run()
    outputs = [m["output"] for m in model.requests[1]["input"] if m.get("type") == "function_call_output"]
    assert "heat exchanger mounts here" in outputs[0] and "Couldn't read" in outputs[1]
    assert [(s.url, s.ok) for s in task.sources] == [("https://example.com/guide.pdf", True),
                                                     ("https://example.com/bad", False)]
    # later rounds are told what was already read
    assert "Pages already read" in model.requests[2]["input"][0]["content"]
    report = (task.folder / "report.md").read_bytes()
    assert report.startswith(b"\xef\xbb\xbf") and b"1 sources read" in report


# ------------------------------------------------------------------ browser fallback, needs you, pages opened by you

class BlockedFetcher:
    def __init__(self, pages=None):
        self.calls = []
        self.pages = pages or {}

    def get(self, url, pages=None):
        self.calls.append(url)
        if url in self.pages:
            return self.pages[url]
        raise BlockedError('The site answered 403. In visible Chrome: The site showed a bot check '
                           '(title "Just a moment...").', url=url, status=403)


def test_blocked_page_goes_on_needs_list_and_research_keeps_going():
    steeda = Page(url="https://steeda.com/x", title="Steeda", kind="html",
                  text="Steeda page text " * 30, via="fast")
    fetcher = BlockedFetcher({"https://steeda.com/x": steeda})
    model = ScriptedModel([
        result(call("fetch_page", url="https://steeda.com/x", why="steeda report"),
               call("fetch_page", url="https://www.mustang7g.com/threads/x.1/", why="Whipple bumper reports")),
        result(finish(0.5)),
        result(finish(0.99, done=True)),
    ])
    events = []
    task = Engine(make_task(min_rounds=1), model, on_event=events.append, fetcher=fetcher).run()

    assert task.status == T.FINISHED and task.rounds == 2
    assert [(s.url, s.via) for s in task.sources if s.ok] == [("https://steeda.com/x", "fast")]
    assert len(task.waiting) == 1
    entry = task.waiting[0]
    assert entry.url == "https://www.mustang7g.com/threads/x.1/" and entry.status == T.PAGE_WAITING
    assert entry.why == "Whipple bumper reports" and entry.round == 1
    assert "403" in entry.error and "bot check" in entry.error
    assert any(e.startswith("Needs you (1 waiting)") and "mustang7g" in e for e in events)
    assert any("still waiting for you" in e for e in events)
    assert any("persistentllm needs" in e for e in events)

    # The model was told to continue, and round 2 lists the page as waiting (not available yet).
    round1_outputs = [m["output"] for m in model.requests[1]["input"] if m.get("type") == "function_call_output"]
    assert "needs-you list" in round1_outputs[1] and "Continue with other sources" in round1_outputs[1]
    round2_brief = model.requests[2]["input"][0]["content"]
    assert "# Pages waiting for the person (not available yet)" in round2_brief
    assert "https://www.mustang7g.com/threads/x.1/" in round2_brief
    assert "# Pages opened by you" not in round2_brief
    assert fetcher.calls.count("https://www.mustang7g.com/threads/x.1/") == 1

    report = (task.folder / "report.md").read_text(encoding="utf-8-sig")
    assert "## How sources were read" in report
    assert "- https://steeda.com/x — read in full (fast reader)" in report
    assert "## Pages not read" in report and "https://www.mustang7g.com/threads/x.1/" in report
    assert "still waiting for you (not read): Whipple bumper reports" in report
    assert "1 page(s) were still waiting for you when the task finished and were not read." in report
    log = (task.folder / "log.jsonl").read_text(encoding="utf-8")
    assert "needs_you" in log and "finished_with_waiting" in log


def test_needs_list_dedupes_caps_and_refuses_extra_pages_in_engine():
    task = make_task()
    events = []
    fetcher = BlockedFetcher()
    engine = Engine(task, ScriptedModel([]), on_event=events.append, fetcher=fetcher)
    outputs = [engine.execute(call("fetch_page", url=f"https://lmr.com/item/{i}", why=f"why {i}"), 1)
               for i in range(T.MAX_WAITING_PAGES)]
    overflow = engine.execute(call("fetch_page", url="https://lmr.com/item/overflow", why="later"), 1)
    duplicate = engine.execute(call("fetch_page", url="https://www.lmr.com/item/0/?utm_source=x",
                                    why="why 0 again"), 1)
    assert "already has 10 waiting pages" in overflow and "wasn't added" in overflow
    assert "still waiting for the person" in duplicate
    # the overflow was tried once, but the duplicate (already listed) never hit the site again
    assert len(fetcher.calls) == T.MAX_WAITING_PAGES + 1
    assert fetcher.calls.count("https://lmr.com/item/0") == 1
    assert len(task.waiting) == T.MAX_WAITING_PAGES
    assert task.waiting[0].requests == 2 and task.waiting[0].why == "why 0 again"
    assert task.ordered_waiting()[0] is task.waiting[0]
    assert sum(1 for e in events if e.startswith("Needs you")) == T.MAX_WAITING_PAGES

    task.waiting[1].status = T.PAGE_SKIPPED
    skipped_reply = engine.execute(call("fetch_page", url="https://lmr.com/item/1"), 2)
    assert "skipped by the person" in skipped_reply


def test_browser_source_is_recorded_with_browser_method_and_shown_in_report():
    thread = Page(url="https://mustang7g.com/t/1", title="Mustang7G thread", kind="html",
                  text="Whipple fits the Dark Horse bumper " * 20, via="browser")
    fetcher = BlockedFetcher({"https://mustang7g.com/t/1": thread})
    model = ScriptedModel([
        result(call("fetch_page", url="https://mustang7g.com/t/1", why="forum thread")),
        result(finish(0.5)),
        result(finish(0.99, done=True)),
    ])
    task = Engine(make_task(min_rounds=1), model, on_event=lambda _: None, fetcher=fetcher).run()
    assert [(s.url, s.via) for s in task.sources] == [("https://mustang7g.com/t/1", "browser")]
    report = (task.folder / "report.md").read_text(encoding="utf-8-sig")
    assert "- https://mustang7g.com/t/1 — read in full (browser)" in report
    assert "## Pages not read" not in report


def post_capture(port, payload, token):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Origin": "chrome-extension://" + "a" * 32, "X-PersistentLLM-Token": token,
               "Content-Type": "application/json"}
    conn.request("POST", "/capture", body=json.dumps(payload).encode(), headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, json.loads(data)


def test_page_opened_by_user_is_announced_read_with_find_and_start_and_shown_in_report(isolated_home):
    token = "tok-engine-test-0123456789abcdef"
    thread_url = "https://www.mustang7g.com/threads/whipple.123/"
    final_url = "https://mustang7g.com/threads/whipple.123/post-1?utm_source=newsletter"
    text = (("Intro paragraph about the build. " * 40)
            + "The heat exchanger clears the Dark Horse bumper with 5 mm to spare. "
            + ("More posts follow. " * 40))
    task = make_task(min_rounds=1)
    server = InboxServer(tasks=[task], token=token, port=0).start()
    events = []
    sent = {}

    def on_event(message):
        events.append(message)
        if message.startswith("Needs you") and "sent" not in sent:
            sent["sent"] = True
            sent["result"] = post_capture(server.port, {
                "url": final_url, "title": "Whipple + Dark Horse bumper", "text": text}, token)

    try:
        model = ScriptedModel([
            result(call("fetch_page", url=thread_url, why="forum reports on bumper fitment"),
                   finish(0.5)),
            result(call("fetch_page", url=thread_url, start=0),
                   call("fetch_page", url=final_url, find="heat exchanger"),
                   call("record_finding", text="Heat exchanger clears the bumper", sources=[final_url],
                        confidence="high")),
            result(finish(0.99, done=True)),
        ])
        task = Engine(task, model, on_event=on_event, fetcher=BlockedFetcher(), inbox=server).run()
    finally:
        server.stop()

    assert sent["result"][0] == 200 and sent["result"][1]["ok"]
    assert task.status == T.FINISHED and task.rounds == 2
    assert any("Got a page from your browser" in e for e in events)
    entry = task.waiting[0]
    assert entry.status == T.PAGE_READ and entry.final_url == final_url
    assert entry.title == "Whipple + Dark Horse bumper" and entry.page_id == "page-1"

    # The next round is told which page arrived and how to read it.
    round2_brief = model.requests[1]["input"][0]["content"]
    assert "# Pages opened by you (ready to read)" in round2_brief
    assert final_url in round2_brief and "Whipple + Dark Horse bumper" in round2_brief
    assert "# Pages waiting for the person" not in round2_brief

    # fetch_page reads the saved page like any other page, including start= and find=.
    outputs = [m["output"] for m in model.requests[2]["input"] if m.get("type") == "function_call_output"]
    assert "Intro paragraph about the build." in outputs[0] and "More posts follow." in outputs[0]
    assert "Whipple + Dark Horse bumper" in outputs[0]
    assert "Passages mentioning: heat exchanger" in outputs[1]
    assert "heat exchanger clears the Dark Horse bumper" in outputs[1]

    assert [(s.url, s.ok, s.via) for s in task.sources] == [(final_url, True, "user")]
    report = (task.folder / "report.md").read_text(encoding="utf-8-sig")
    assert f"- {final_url} — read in full (opened by you)" in report
    assert "1 sources read" in report and "## Pages not read" not in report
    log = (task.folder / "log.jsonl").read_text(encoding="utf-8")
    assert "page_arrived" in log and token not in log


def test_skip_from_another_process_is_applied_and_inbox_stops_listing_it(isolated_home):
    task = make_task()
    entry, _ = task.add_waiting("https://lmr.com/a", "price", round=1)
    task.save()
    server = InboxServer(tasks=[task], token="tok-skip-test-0123456789abcdef", port=0).start()
    try:
        # Simulate `persistentllm needs ID --skip 1` in another terminal.
        disk = T.load_task(task.id)
        disk.waiting[0].status = T.PAGE_SKIPPED
        disk.save()
        storage.write_private_json(task.folder / "skipped.json", {"urls": ["https://lmr.com/a"]})
        assert server.needs_payload()["pages"] == []
        engine = Engine(task, ScriptedModel([]), on_event=lambda _: None,
                        fetcher=BlockedFetcher(), inbox=server)
        engine._drain_inbox()
        assert entry.status == T.PAGE_SKIPPED
        reply = engine.execute(call("fetch_page", url="https://lmr.com/a"), 2)
        assert "skipped by the person" in reply
    finally:
        server.stop()


def test_report_marks_how_each_page_was_read_and_pages_never_read():
    task = make_task(min_rounds=1)
    task.sources = [
        T.Source(url="https://fast.example/a", kind="html", ok=True, via=T.VIA_FAST),
        T.Source(url="https://browser.example/b", kind="html", ok=True, via=T.VIA_BROWSER),
        T.Source(url="https://user.example/c", kind="html", ok=True, via=T.VIA_USER),
        T.Source(url="https://fail.example/d", kind="html", ok=False, error="The site answered 404."),
    ]
    task.waiting = [
        T.WaitingPage(url="https://wait.example/e", why="forum reports", status=T.PAGE_WAITING, error="403"),
        T.WaitingPage(url="https://skip.example/f", why="not needed", status=T.PAGE_SKIPPED),
        T.WaitingPage(url="https://arrived.example/g", why="part page", status=T.PAGE_ARRIVED,
                      final_url="https://arrived.example/g/post-1", title="Arrived"),
    ]
    engine = Engine(task, ScriptedModel([]), on_event=lambda _: None)
    section = engine._report_pages_section()
    assert "## How sources were read" in section
    assert "- https://fast.example/a — read in full (fast reader)" in section
    assert "- https://browser.example/b — read in full (browser)" in section
    assert "- https://user.example/c — read in full (opened by you)" in section
    assert "## Pages not read" in section
    assert "- https://wait.example/e — still waiting for you (not read): forum reports" in section
    assert "- https://skip.example/f — skipped by you (not read): not needed" in section
    assert "https://arrived.example/g/post-1 — opened by you, but not read before the task ended" in section
    assert "- https://fail.example/d — could not be read: The site answered 404." in section
    assert "1 page(s) were still waiting for you when the task finished and were not read." in section


class OnePageInbox:
    """Delivers a page the person opened once `when()` is true."""

    def __init__(self, when):
        self.when, self.sent = when, False

    def drain(self, task):
        if self.sent or not self.when():
            return []
        self.sent = True
        entry = task.waiting[0]
        entry.status, entry.page_id, entry.final_url = T.PAGE_ARRIVED, "page-1", entry.url
        storage.write_private_json(task.folder / "pages" / "page-1.json",
                                   {"url": entry.url, "title": "Thread", "text": "Post text " * 30})
        return [entry]


@pytest.mark.parametrize("read_it", [True, False])
@pytest.mark.parametrize("during_review", [True, False])
def test_opened_page_gets_one_round_before_finishing(read_it, during_review):
    url = "https://mustang7g.com/threads/x.1/"
    task = make_task(min_rounds=1)
    task.add_waiting(url, "Fitment", round=1)
    steps = [result(finish(0.99, done=True))]
    if read_it:
        steps.append(result(call("fetch_page", url=url)))
    steps.append(result(finish(0.99, done=True)))
    model = ScriptedModel(steps)
    ready = (lambda: task.reviews >= 1) if during_review else (lambda: task.rounds >= 1)
    Engine(task, model, on_event=lambda _m: None, inbox=OnePageInbox(ready)).run()
    assert task.status == T.FINISHED and task.rounds == 2
    assert task.waiting[0].status == (T.PAGE_READ if read_it else T.PAGE_ARRIVED)


# ------------------------------------------------------------------ tokens

USAGE = {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400},
         "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 1050}


def test_tokens_from_rounds_review_and_report_are_counted_logged_and_shown(isolated_home, capsys):
    model = ScriptedModel([result(finish(0.99, done=True))] * 3)

    def respond(**kw):
        r = model(**kw)
        return Result(text=r.text, output=r.output, usage=USAGE)

    task = Engine(make_task(), respond, on_event=lambda _: None).run()
    n = len(model.requests)
    assert task.reviews and task.requests == task.token_requests == n
    saved = T.load_task(task.id)
    assert (saved.tokens_in, saved.tokens_cached, saved.tokens_out, saved.tokens_reasoning) == (
        1000 * n, 400 * n, 50 * n, 20 * n)
    log = [json.loads(x) for x in (task.folder / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(e["input"] + e["output"] for e in log if e["event"] == "tokens") == 1050 * n
    assert f"Tokens: {1050 * n:,} (" in (task.folder / "report.md").read_text(encoding="utf-8-sig")
    main(["show", task.id])
    out = capsys.readouterr().out
    assert f"Tokens: {1050 * n:,} (" in out and "requests)" not in out


def test_tokens_say_when_some_requests_were_not_counted():
    task = make_task()
    task.requests = 113
    assert task.tokens_text() == "not recorded"
    for bad in (None, {}, [], {"total_tokens": 5}, {"input_tokens": "9", "output_tokens": None}):
        assert task.add_usage(bad) == {}
    task.requests += 1
    task.add_usage({"input_tokens": 1000, "input_tokens_details": None, "output_tokens": 50})
    assert task.tokens_text().endswith("from 1 of 114 requests") and task.tokens_text().startswith("1,050 ")
