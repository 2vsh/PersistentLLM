"""The "keep going" engine.

A task runs in rounds. Each round the model:
  1. reads the goal, the scope, the work plan (open questions) and everything found so far,
  2. works on the most important open questions, using tools to record findings with
     sources, add follow-up questions it uncovers, and close questions it has answered,
  3. ends the round with an honest self-assessment: confidence, remaining gaps, done or not.

After each round the engine checks the stop rules from the scope. Every change is saved
to disk as it happens, so stopping (Ctrl+C), a crash, or a usage limit loses almost nothing.
When the ChatGPT plan limit is hit, the task waits and tries again later.
At the end, the model writes a detailed report from the findings.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from . import tasks as T
from .fetch import FetchError, Fetcher, render
from .errors import (IncompleteResponse, PersistentLLMError, TemporarilyUnavailable, UnsupportedRequest,
                     UsageLimitReached)
from .scope import CONFIDENT, DIMINISHING, TIME

MAX_CALLS_PER_ROUND = 16
LIMIT_BACKOFF_MINUTES = (30, 60, 120)      # then 120 each time after
OUTAGE_BACKOFF_MINUTES = (2, 5, 10)
MAX_OUTAGE_WAITS = 6
STATE_CHAR_BUDGET = 60_000                 # cap on how much saved state goes into each round
MAX_REVIEW_CALLS = 6
REVIEWS_BY_DEPTH = {"quick": 1, "thorough": 3, "exhaustive": 6}

WORKER_INSTRUCTIONS = """You are PersistentLLM, a meticulous researcher and builder who keeps working on one
task until it is truly complete. First answers are easy; the value you add is in the details
that usually get missed. Every round, push the work deeper rather than restating it.

How to work:
- Work on the most important open questions in the plan (usually 1 to 3 per round).
- Record every concrete, useful fact with record_finding, as you learn it. Be specific:
  part numbers, model years, measurements, versions, prices, names, dates, exact quotes.
  Include source URLs when you have them. Mark confidence honestly: "high" only when
  verified by a reliable or multiple sources, "low" for unverified, single-forum or recalled claims.
- When anything is uncertain, conflicting, or opens a new angle, add follow-up questions with
  add_work_items. Think about: alternatives and options, compatibility and fitment, edge cases,
  what real users report (forums, reviews), what could go wrong, costs, prerequisites,
  and how the pieces combine. Look for people who have already tried the exact combination.
- Close a question with close_work_item only once findings really answer it, or drop it with
  a reason if it turns out not to matter.
- End every round by calling finish_round with an honest self-assessment. Your confidence is
  how sure you are the whole task is answered completely and correctly, not how good the
  current answer sounds. List the concrete gaps that remain.
- Read sources, don't just search them. Use web_search to find pages, then fetch_page to read
  the ones that matter in full: manufacturer product pages, installation instructions (PDFs),
  parts catalogs, and whole forum threads. Search snippets are leads, not evidence. Use
  fetch_page's `find` to jump to the relevant part of a long page or PDF.
- Hunt for real-world reports. Search forums and communities directly (for example Reddit,
  enthusiast forums such as model-specific boards, YouTube build videos) with several phrasings,
  and look for people who combined the exact parts or did the exact thing in question.
- Cite the URL you actually read in record_finding, not one you only saw in search results.
- Never invent sources or facts. If you can't verify something, say so and record it as low
  confidence, or add a question to verify it.
- Follow the scope you are given. It says what the person wants and when to stop."""

PLANNING_NOTE = """This is the first round. Before researching, break the task into a thorough work plan
with add_work_items: every sub-question, option, comparison, check and consideration needed for a
complete answer. Aim for breadth now; you can add more later. You may start on the most important
items in this round too. Then call finish_round."""

REVIEW_INSTRUCTIONS = """You are a skeptical reviewer checking whether a research task is really finished.
The worker wants to stop. Your job is to catch what's missing before the person sees the result.
Read the task, the scope and the findings. Look for:
- anything marked unconfirmed, unverified, low confidence, or "check this", that could be checked;
- options, alternatives or sub-questions the task implies but nobody covered;
- claims resting on one source, on search snippets, or on no source;
- conflicts between findings that were never resolved;
- real-world evidence the task asked for (forum reports, builds, reviews) that is missing;
- prices, part numbers, years or compatibility details that are stated vaguely.
Respect the scope: a quick task needs only the essentials; an exhaustive one needs everything.
Call add_work_items for each concrete gap worth more work (specific, answerable questions).
Then call review_verdict: approve=true only if nothing important that the scope calls for is missing."""

REPORT_INSTRUCTIONS = """You are writing the final report for a task that was researched over many rounds.
Use ONLY the findings provided (cite them by id like [F12], and include their source URLs).
Be detailed and specific; the person wants the details, not a summary of a summary.

Structure (Markdown):
# <short title>
## Answer
The direct answer or recommendation, in a few paragraphs.
## Details
Organized by topic or option, covering everything that matters. Use tables to compare options.
## Considerations and risks
What to watch out for, prerequisites, compatibility problems, costs, trade-offs.
## Conflicting or unverified information
Where sources disagree or claims are low confidence, and how much that matters.
## Open questions
What is still unknown and how the person could find out.
## Sources
Every source URL, with the finding ids that use it. Mark which ones were read in full
(listed under "Sources read") and which came only from search results."""


def _function(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}


TOOLS = [
    _function("add_work_items", "Add questions or work items to the plan.", {
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string", "description": "The question or piece of work."},
            "why": {"type": "string", "description": "Why it matters for the task."},
            "parent": {"type": "string", "description": "Id of the item this follows from, if any."},
        }, "required": ["text"], "additionalProperties": False}},
    }, ["items"]),
    _function("record_finding", "Save a concrete fact or result.", {
        "text": {"type": "string", "description": "The finding, specific and self-contained."},
        "item": {"type": "string", "description": "Id of the work item it answers (e.g. Q3)."},
        "sources": {"type": "array", "items": {"type": "string"}, "description": "Source URLs."},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    }, ["text", "confidence"]),
    _function("close_work_item", "Mark a work item answered (done) or not worth pursuing (dropped).", {
        "id": {"type": "string"},
        "status": {"type": "string", "enum": ["done", "dropped"]},
        "why": {"type": "string", "description": "What answered it, or why it was dropped."},
    }, ["id", "status"]),
    _function("fetch_page", "Read a web page, PDF or forum thread as text. Long pages come in parts.", {
        "url": {"type": "string"},
        "find": {"type": "string", "description": "Optional words to jump to: returns only matching passages."},
        "start": {"type": "integer", "description": "Character offset to continue reading from."},
        "pages": {"type": "string", "description": "PDF pages to read, e.g. '40-45'."},
    }, ["url"]),
    _function("finish_round", "End this round with an honest self-assessment.", {
        "confidence": {"type": "number", "description": "0 to 1: how sure you are the WHOLE task is complete and correct."},
        "gaps": {"type": "array", "items": {"type": "string"}, "description": "Concrete things still missing."},
        "summary": {"type": "string", "description": "What this round accomplished."},
        "done": {"type": "boolean", "description": "True only if nothing important remains."},
    }, ["confidence", "gaps", "summary", "done"]),
]


REVIEW_TOOLS = [
    _function("review_verdict", "Give your verdict on whether the task can stop.", {
        "approve": {"type": "boolean"},
        "reasons": {"type": "array", "items": {"type": "string"}, "description": "What's missing, or why it's complete."},
    }, ["approve", "reasons"]),
]


class Engine:
    def __init__(self, task: T.Task, respond: Callable[..., Any],
                 on_event: Callable[[str], Any] = print,
                 sleep: Callable[[float], Any] = time.sleep,
                 clock: Callable[[], float] = time.time,
                 wait_on_limit: bool = True, fetcher: Any | None = None):
        self.task = task
        self.respond = respond
        self.on_event = on_event
        self.sleep = sleep
        self.clock = clock
        self.wait_on_limit = wait_on_limit
        self._round_gain = 0
        self._round_finished: T.Assessment | None = None
        self._fetcher = fetcher
        self._hard_stop = False
        self._review_ok = False
        self._verdict: dict[str, Any] | None = None

    # ================================================================ main loop

    def run(self) -> T.Task:
        task = self.task
        if task.status == T.FINISHED:
            return task
        task.status = T.RUNNING
        task.save()
        task.log("start", rounds=task.rounds, scope=task.scope.describe())
        self.on_event(f"Working on: {task.goal}")
        self.on_event(f"Scope: {task.scope.describe()}")
        try:
            while True:
                reason = self.stop_reason()
                if reason and not self._hard_stop and task.reviews < self.max_reviews():
                    if not self._guarded(self.review):
                        return task
                    if not self._review_ok:
                        continue
                if reason:
                    break
                if not self._guarded(self.run_round):
                    return task  # paused on a limit, without waiting
            task.stop_reason = reason
            task.log("stop", reason=reason)
            self.on_event(f"Stopping: {reason}. Writing the report...")
            if not self._guarded(self.write_report):
                return task
            task.status = T.FINISHED
            task.save()
            self.on_event(f"Done. Report: {task.folder / 'report.md'}")
            return task
        except KeyboardInterrupt:
            task.status = T.STOPPED
            task.save()
            task.log("stopped_by_user")
            raise

    def _guarded(self, step: Callable[[], Any]) -> bool:
        """Run a step, waiting out usage limits and outages. False means paused without waiting."""
        outages = 0
        while True:
            try:
                step()
                return True
            except UsageLimitReached:
                wait = LIMIT_BACKOFF_MINUTES[min(self.task.limit_waits, len(LIMIT_BACKOFF_MINUTES) - 1)]
                self.task.limit_waits += 1
                if not self._pause(wait, "ChatGPT usage limit reached"):
                    return False
            except (TemporarilyUnavailable, IncompleteResponse) as exc:
                outages += 1
                if outages > MAX_OUTAGE_WAITS:
                    self.task.status = T.FAILED
                    self.task.stop_reason = f"OpenAI kept failing: {exc}"
                    self.task.save()
                    raise
                wait = OUTAGE_BACKOFF_MINUTES[min(outages - 1, len(OUTAGE_BACKOFF_MINUTES) - 1)]
                if not self._pause(wait, f"OpenAI temporarily unavailable ({exc})"):
                    return False

    def _pause(self, minutes: float, why: str) -> bool:
        task = self.task
        task.status = T.WAITING
        task.resume_after = self.clock() + minutes * 60
        task.save()
        task.log("pause", why=why, minutes=minutes)
        resume_at = time.strftime("%H:%M", time.localtime(task.resume_after))
        if not self.wait_on_limit:
            self.on_event(f"{why}. Paused; resume after {resume_at} with `persistentllm resume {task.id}`.")
            return False
        self.on_event(f"{why}. Waiting until about {resume_at}, then continuing (Ctrl+C to stop).")
        while self.clock() < task.resume_after:
            self.sleep(min(60.0, max(task.resume_after - self.clock(), 0.0)))
        task.status = T.RUNNING
        task.save()
        task.log("resume")
        return True

    # ================================================================ stop rules

    def max_reviews(self) -> int:
        return REVIEWS_BY_DEPTH.get(self.task.scope.depth, 3)

    def stop_reason(self) -> str:
        task, scope = self.task, self.task.scope
        self._hard_stop = True
        if task.active_seconds >= scope.max_hours * 3600:
            return f"time budget of {scope.max_hours:g} h used"
        if task.requests >= scope.max_requests:
            return f"request budget of {scope.max_requests} used"
        self._hard_stop = False
        if task.rounds < scope.min_rounds:
            return ""
        last = task.assessments[-1] if task.assessments else None
        open_items = task.open_items()
        # Open questions block a confident stop, whatever the model says about being done.
        if CONFIDENT in scope.stop_rules and last and last.confidence >= scope.confidence \
                and not open_items:
            return f"confident the task is complete ({last.confidence:.0%})"
        recent = task.gains[-scope.stale_rounds:]
        stale = len(recent) >= scope.stale_rounds and all(g <= 1 for g in recent)
        if DIMINISHING in scope.stop_rules and stale:
            return f"the last {scope.stale_rounds} rounds found little new"
        if TIME in scope.stop_rules and stale and not open_items:
            return "nothing left to work on"
        if not open_items and last and last.done:
            return "nothing left to work on"
        return ""

    # ================================================================ one round

    def run_round(self) -> None:
        task = self.task
        number = task.rounds + 1
        self._round_gain = 0
        self._round_finished = None
        started = self.clock()
        task.log("round_start", round=number)
        self.on_event(f"Round {number}: {len(task.open_items())} open questions, "
                      f"{len(task.findings)} findings so far")

        convo: list[dict[str, Any]] = [{"role": "user", "content": self.round_brief(number)}]
        nudges = 0
        try:
            for _ in range(MAX_CALLS_PER_ROUND):
                if task.requests >= task.scope.max_requests:
                    break
                result = self._call(convo)
                task.log("response", types=[o.get("type") for o in result.output],
                         calls=[c.get("name") for c in result.function_calls], text=result.text[:300])
                if result.text.strip():
                    convo.append({"role": "assistant", "content": result.text})
                calls = result.function_calls
                if not calls:
                    nudges += 1
                    if nudges > 2:
                        break
                    convo.append({"role": "user", "content": "Use the tools to record your work, "
                                                             "then call finish_round."})
                    continue
                for call in calls:
                    output = self.execute(call, number)
                    convo.append({"type": "function_call", "call_id": call.get("call_id", ""),
                                  "name": call.get("name", ""), "arguments": call.get("arguments", "{}")})
                    convo.append({"type": "function_call_output", "call_id": call.get("call_id", ""),
                                  "output": output})
                if self._round_finished:
                    break
        finally:
            task.active_seconds += self.clock() - started
            task.save()

        if not self._round_finished:
            self._round_finished = T.Assessment(round=number, confidence=task.last_confidence,
                                                gaps=["Round ended without a self-assessment."],
                                                summary="(no summary)")
        task.assessments.append(self._round_finished)
        task.gains.append(self._round_gain)
        task.rounds = number
        task.save()
        a = self._round_finished
        task.log("round_end", round=number, gain=self._round_gain, confidence=a.confidence, done=a.done)
        self.on_event(f"  confidence {a.confidence:.0%}, {self._round_gain} new; {a.summary[:200]}")

    def _call(self, convo: list[dict[str, Any]]) -> Any:
        task = self.task
        tools = list(TOOLS) + ([{"type": "web_search"}] if task.web_search else [])
        task.requests += 1
        try:
            return self.respond(model=task.model, instructions=WORKER_INSTRUCTIONS, input=convo, tools=tools)
        except UnsupportedRequest as exc:
            if task.web_search:
                task.web_search = False
                task.log("web_search_disabled", error=str(exc))
                self.on_event("  (built-in web search isn't allowed here; continuing without it)")
                task.requests += 1
                return self.respond(model=task.model, instructions=WORKER_INSTRUCTIONS, input=convo,
                                    tools=list(TOOLS))
            raise

    def round_brief(self, number: int) -> str:
        task = self.task
        parts = [f"# Task\n{task.goal}", f"# Scope\n{task.scope.describe()}",
                 f"# Progress\nRound {number}. {task.requests} requests and "
                 f"{task.active_seconds / 60:.0f} minutes used so far."]
        if task.assessments:
            last = task.assessments[-1]
            gaps = "\n".join(f"- {g}" for g in last.gaps) or "- (none listed)"
            parts.append(f"# Your last self-assessment\nConfidence {last.confidence:.0%}. "
                         f"{last.summary}\nGaps you listed:\n{gaps}")
        open_items = task.open_items()
        if open_items:
            parts.append("# Open questions\n" + "\n".join(
                f"- {i.id}: {i.text}" + (f" (why: {i.why})" if i.why else "") for i in open_items))
        closed = [i for i in task.items if i.status != "open"]
        if closed:
            parts.append("# Closed questions\n" + "\n".join(f"- {i.id} [{i.status}]: {i.text}" for i in closed))
        if task.findings:
            parts.append("# Findings so far\n" + self._findings_text(STATE_CHAR_BUDGET))
        read = [x for x in task.sources if x.ok]
        if read:
            parts.append("# Pages already read (re-read only if you need a different part)\n"
                         + "\n".join(f"- {x.url}" for x in read[-80:]))
        if number == 1 and not task.items:
            parts.append(PLANNING_NOTE)
        else:
            parts.append("Continue the work. Go deeper on the open questions and the gaps, "
                         "then call finish_round.")
        return "\n\n".join(parts)

    def _findings_text(self, budget: int) -> str:
        lines = [f"- {f.id} ({f.confidence}{', ' + f.item if f.item else ''}): {f.text}"
                 + (f" Sources: {', '.join(f.sources)}" if f.sources else "")
                 for f in self.task.findings]
        text = "\n".join(lines)
        if len(text) <= budget:
            return text
        # Keep the newest findings in full and the oldest as short stubs.
        kept: list[str] = []
        used = 0
        for line in reversed(lines):
            if used + len(line) > budget * 0.8:
                break
            kept.append(line)
            used += len(line) + 1
        older = lines[: len(lines) - len(kept)]
        stubs = [s[:160] for s in older]
        return "\n".join(stubs + list(reversed(kept)))[: budget + 2000]

    # ================================================================ tools

    def execute(self, call: dict[str, Any], number: int) -> str:
        task = self.task
        name = call.get("name", "")
        try:
            args = json.loads(call.get("arguments") or "{}")
        except ValueError:
            return "Error: arguments were not valid JSON."
        if not isinstance(args, dict):
            return "Error: arguments must be an object."
        try:
            if name == "add_work_items":
                added = []
                existing = {i.text.strip().lower() for i in task.items}
                for entry in args.get("items", []) or []:
                    text = str(entry.get("text", "")).strip()
                    if not text or text.lower() in existing:
                        continue
                    item = T.WorkItem(id=task.next_item_id(), text=text, why=str(entry.get("why", "")),
                                      parent=str(entry.get("parent", "")))
                    task.items.append(item)
                    existing.add(text.lower())
                    added.append(item.id)
                self._round_gain += len(added)
                out = f"Added {', '.join(added) or 'nothing (duplicates)'}."
            elif name == "record_finding":
                text = str(args.get("text", "")).strip()
                if not text:
                    return "Error: text is required."
                finding = T.Finding(id=task.next_finding_id(), text=text, item=str(args.get("item", "")),
                                    sources=[str(s) for s in args.get("sources", []) or []],
                                    confidence=args.get("confidence", "medium"), round=number)
                task.findings.append(finding)
                self._round_gain += 1
                out = f"Saved {finding.id}."
            elif name == "close_work_item":
                item = task.item(str(args.get("id", "")))
                if not item:
                    return f"Error: no work item {args.get('id')}."
                item.status = args.get("status", "done") if args.get("status") in ("done", "dropped") else "done"
                item.why = str(args.get("why", item.why))
                out = f"{item.id} marked {item.status}."
            elif name == "fetch_page":
                return self._fetch(args)
            elif name == "review_verdict":
                self._verdict = {"approve": bool(args.get("approve")),
                                 "reasons": [str(r) for r in args.get("reasons", []) or []]}
                out = "Verdict recorded."
            elif name == "finish_round":
                conf = float(args.get("confidence", 0))
                conf = conf / 100 if conf > 1 else conf
                self._round_finished = T.Assessment(
                    round=number, confidence=min(max(conf, 0.0), 1.0),
                    gaps=[str(g) for g in args.get("gaps", []) or []],
                    summary=str(args.get("summary", "")), done=bool(args.get("done", False)))
                out = "Round recorded."
            else:
                return f"Error: unknown tool {name}."
        except (TypeError, ValueError, AttributeError) as exc:
            return f"Error: {exc}"
        task.save()
        task.log("tool", name=name, result=out)
        return out

    def _fetch(self, args: dict[str, Any]) -> str:
        task = self.task
        url = str(args.get("url", "")).strip()
        if not url:
            return "Error: url is required."
        if self._fetcher is None:
            self._fetcher = Fetcher()
        try:
            page = self._fetcher.get(url, pages=args.get("pages"))
        except FetchError as exc:
            task.add_source(T.Source(url=url, fetched_at=self.clock(), ok=False, error=str(exc)))
            task.save()
            task.log("fetch_failed", url=url, error=str(exc))
            return f"Couldn't read {url}: {exc} Try another source."
        task.add_source(T.Source(url=page.url, title=page.title, kind=page.kind, fetched_at=self.clock(),
                                 chars=len(page.text)))
        task.save()
        task.log("fetch", url=page.url, kind=page.kind, chars=len(page.text))
        return render(page, find=args.get("find"), start=args.get("start") or 0)

    # ================================================================ review

    def review(self) -> None:
        """A skeptic pass before stopping. Sets self._review_ok; gaps become new work items."""
        task = self.task
        self._verdict = None
        before = len(task.items)
        brief = self._state_brief(include_open=True)
        convo: list[dict[str, Any]] = [{"role": "user", "content": brief}]
        tools = [t for t in TOOLS if t["name"] == "add_work_items"] + REVIEW_TOOLS
        for _ in range(MAX_REVIEW_CALLS):
            task.requests += 1
            result = self.respond(model=task.model, instructions=REVIEW_INSTRUCTIONS, input=convo, tools=tools)
            if result.text.strip():
                convo.append({"role": "assistant", "content": result.text})
            calls = result.function_calls
            if not calls:
                break
            for call in calls:
                output = self.execute(call, task.rounds)
                convo.append({"type": "function_call", "call_id": call.get("call_id", ""),
                              "name": call.get("name", ""), "arguments": call.get("arguments", "{}")})
                convo.append({"type": "function_call_output", "call_id": call.get("call_id", ""), "output": output})
            if self._verdict is not None:
                break
        verdict = self._verdict or {"approve": True, "reasons": ["(no verdict given)"]}
        added = len(task.items) - before
        if not verdict["approve"] and added == 0:
            for reason in verdict["reasons"]:
                task.items.append(T.WorkItem(id=task.next_item_id(), text=reason, why="raised in review"))
            added = len(verdict["reasons"])
        task.reviews += 1
        self._review_ok = verdict["approve"] and added == 0
        task.save()
        task.log("review", approve=verdict["approve"], added=added, reasons=verdict["reasons"])
        if self._review_ok:
            self.on_event("Review: nothing important missing.")
        else:
            self.on_event(f"Review: not done yet, {added} new questions. Continuing.")

    def _state_brief(self, include_open: bool) -> str:
        task = self.task
        items = "\n".join(f"- {i.id} [{i.status}]: {i.text}" for i in task.items)
        last = task.assessments[-1] if task.assessments else None
        read = "\n".join(f"- {x.url} ({x.kind})" for x in task.sources if x.ok) or "(none)"
        return (f"# Task\n{task.goal}\n\n# Scope\n{task.scope.describe()}\n\n"
                + (f"# Worker's last self-assessment\nConfidence {last.confidence:.0%}. Gaps: "
                   f"{'; '.join(last.gaps) or 'none'}\n\n" if last else "")
                + f"# Questions\n{items or '(none)'}\n\n# Sources read\n{read}\n\n"
                f"# Findings\n{self._findings_text(120_000)}")

    # ================================================================ report

    def write_report(self) -> None:
        task = self.task
        brief = f"# Why work stopped\n{task.stop_reason}\n\n" + self._state_brief(include_open=True)
        task.requests += 1
        result = self.respond(model=task.model, instructions=REPORT_INSTRUCTIONS, input=brief)
        read = sum(1 for x in task.sources if x.ok)
        stats = (f"\n\n---\n_PersistentLLM: {task.rounds} rounds, {task.requests} requests, "
                 f"{task.active_seconds / 60:.0f} min of work, {len(task.findings)} findings, "
                 f"{read} sources read, {task.reviews} reviews. "
                 f"Stopped because {task.stop_reason}._\n")
        # utf-8-sig adds a byte-order mark so Windows PowerShell 5.1 and Notepad show dashes and
        # quotes correctly instead of "â€”".
        (task.folder / "report.md").write_text(result.text.strip() + stats, encoding="utf-8-sig")
        task.log("report_written", chars=len(result.text))


def start_task(goal: str, scope: Any, model: str, web_search: bool = True) -> T.Task:
    task = T.Task(id=T.new_task_id(goal), goal=goal, scope=scope, model=model, web_search=web_search)
    task.save()
    task.log("created", goal=goal, scope=scope.to_dict())
    return task


__all__ = ["Engine", "start_task", "TOOLS", "PersistentLLMError"]
