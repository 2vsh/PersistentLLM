import json

import pytest

from persistentllm import helper as H, tasks as T
from persistentllm.cli import main
from persistentllm.client import Result
from persistentllm.engine import Engine, start_task
from persistentllm.errors import NotEligible, UsageLimitReached
from persistentllm.fetch import Page
from persistentllm.scope import Scope

FILLER = "Nothing of interest in this line of the thread.\n"
FACT_LINE = "I fitted bumper cover PR3Z\u201117D957\u2011CEPTM and had to trim 12 mm off the duct.\n"
URL = "https://forum.example/threads/bumper.1/"
USAGE = {"input_tokens": 100, "output_tokens": 10}


def call(name, **args):
    return {"type": "function_call", "call_id": name, "name": name, "arguments": json.dumps(args)}


def facts(*pairs, about="A forum thread"):
    return Result(text="", output=[call("save_facts", about=about,
                                        facts=[{"fact": f, "quote": q} for f, q in pairs])], usage=USAGE)


GOOD = ("PR3Z-17D957-CEPTM needed 12 mm trimmed off the duct", "PR3Z-17D957-CEPTM and had to  trim 12 MM")


class Pages:
    def __init__(self, text):
        self.text = text

    def get(self, url, pages=None):
        return Page(url=url, title="Bumper thread", kind="html", text=self.text)


class Models:
    """Main model: fetches once per round, then finishes. Helper: plays the given answers."""

    def __init__(self, helper_answers, **fetch_args):
        self.answers = list(helper_answers)
        self.fetch_args = fetch_args
        self.main, self.helper = [], []

    def __call__(self, *, model, input, instructions=None, tools=None, **_):
        entry = {"input": list(input) if isinstance(input, list) else input, "tools": tools}
        if model == "cheap":
            self.helper.append(entry)
            answer = self.answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return answer
        self.main.append(entry)
        if tools is None:
            return Result(text="# Report", usage=USAGE)
        if any(t.get("name") == "review_verdict" for t in tools):
            return Result(text="", output=[call("review_verdict", approve=True, reasons=[])], usage=USAGE)
        if len(self.main) == 1:
            return Result(text="", output=[call("fetch_page", url=URL, why="trimming", **self.fetch_args)], usage=USAGE)
        return Result(text="", output=[call("finish_round", confidence=0.99, gaps=[], summary="s", done=True)],
                      usage=USAGE)

    def page_seen(self):
        return next(m["output"] for m in self.main[1]["input"] if m.get("type") == "function_call_output")


def make(helper="cheap", **scope):
    return start_task("Fit the bumper", Scope(**{"min_rounds": 1, **scope}).validated(), model="main",
                      helper_model=helper)


def run(models, text, task=None, **kw):
    return Engine(task or make(), models, on_event=lambda _: None, fetcher=Pages(text), **kw).run()


LONG = FILLER * 200 + FACT_LINE + FILLER * 50


def test_long_page_goes_to_helper_and_invented_quotes_are_dropped(isolated_home):
    models = Models([facts(GOOD, ("It bolts straight on", "bolts straight on with no trimming"), ("No quote", ""))])
    task = run(models, LONG)
    seen = models.page_seen()
    assert "needed 12 mm trimmed" in seen and "bolts straight on" not in seen
    assert "2 fact(s) were dropped" in seen and FILLER.strip() not in seen and "CHECK" not in seen
    prompt = models.helper[0]["input"]
    assert "trimming" in prompt and "Fit the bumper" in prompt and FACT_LINE.strip() in prompt
    assert task.helper_requests == 1 and task.requests == len(models.main) + 1
    assert task.helper_tokens == 110 and "110 of the total by the helper" in task.tokens_text()
    report = (task.folder / "report.md").read_text(encoding="utf-8-sig")
    assert "facts picked out by helper model cheap (fast reader)" in report and "read in full (fast" not in report


@pytest.mark.parametrize("text, fetch_args, helper", [
    ("short page " + FACT_LINE, {}, "cheap"),          # short page
    (LONG, {"full": True}, "cheap"), (LONG, {"find": "duct"}, "cheap"), (LONG, {"start": 5}, "cheap"),
    (LONG, {}, ""),                                     # helper off
])
def test_main_model_reads_the_page_itself(isolated_home, text, fetch_args, helper):
    models = Models([], **fetch_args)
    run(models, text, make(helper))
    assert not models.helper and "helper model" not in models.page_seen().lower()
    fetch = next(t for t in models.main[0]["tools"] if t.get("name") == "fetch_page")
    assert ("full" in fetch["parameters"]["properties"]) == bool(helper)


@pytest.mark.parametrize("answer", [Result(text="I can't"), Result(text="", output=[call("save_facts", facts="x")])])
def test_unusable_answer_falls_back_to_the_page(isolated_home, answer):
    models = Models([answer])
    task = run(models, LONG)
    assert FILLER.strip() in models.page_seen() and task.status == T.FINISHED
    assert "read in full" in (task.folder / "report.md").read_text(encoding="utf-8-sig")


def test_refused_helper_model_is_turned_off_and_work_continues(isolated_home):
    models = Models([NotEligible("model not available")])
    task = run(models, LONG)
    assert task.status == T.FINISHED and len(models.helper) == 1 and FILLER.strip() in models.page_seen()


def test_usage_limit_in_helper_pauses_like_any_other(isolated_home):
    task = run(Models([UsageLimitReached("limit")]), LONG, wait_on_limit=False)
    assert task.status == T.WAITING and not task.findings


def test_helper_never_uses_the_last_requests(isolated_home):
    models = Models([])
    run(models, FILLER * 2000, make(max_requests=4))
    assert not models.helper and models.page_seen()


def test_parts_cover_the_page_with_overlap_and_say_when_cut_off():
    text = "".join(f"line {i}\n" for i in range(12_000))
    parts, covered = H.split_parts(text)
    assert covered == len(text) and all(len(p) <= H.PART_CHARS for p in parts) and len(parts) > 2
    assert all(b[:H.PART_OVERLAP] == a[-H.PART_OVERLAP:] for a, b in zip(parts, parts[1:]))
    huge = "x" * (H.PART_CHARS * H.MAX_PARTS * 2)
    reading = H.read_page(lambda **_: facts(), Page(URL, "t", "html", huge), "g", "", [])
    assert reading.chars_read < len(huge) and "NOT READ" in H.render_reading(Page(URL, "t", "html", huge), reading)


def test_numbers_missing_from_the_quote_are_flagged():
    quote = "cover PR3Z-17D957-CEPTM, trimmed 12 mm on my 2024 GT"
    assert H.unsupported_codes("PR3Z-17D957-CEPTM needs 12 mm on a 2024 GT", quote) == []
    assert H.unsupported_codes("PR3Z-17D957-BA needs 15 mm", quote) == ["15", "pr3z-17d957-ba"]


def test_cli_turns_helper_on_and_off(isolated_home, monkeypatch, capsys):
    task = make("")
    monkeypatch.setattr("persistentllm.cli._engine", lambda t, *_a: type("E", (), {"run": lambda _s: t})())
    main(["resume", task.id, "--helper-model", "gpt-cheap"])
    assert T.load_task(task.id).helper_model == "gpt-cheap"
    main(["show", task.id])
    assert "Helper model: gpt-cheap" in capsys.readouterr().out
    main(["resume", task.id])
    assert T.load_task(task.id).helper_model == "gpt-cheap"
    main(["resume", task.id, "--helper-model", "off"])
    assert T.load_task(task.id).helper_model == ""
