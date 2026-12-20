import json

import pytest

from persistentllm import tasks as T
from persistentllm.client import Result
from persistentllm.engine import Engine, start_task
from persistentllm.errors import UnsupportedRequest, UsageLimitReached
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
