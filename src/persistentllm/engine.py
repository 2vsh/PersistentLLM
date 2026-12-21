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
from contextlib import nullcontext
from typing import Any, Callable

from . import helper as H
from . import tasks as T
from .fetch import BlockedError, FetchError, Fetcher, Page, render
from .matching import urls_match
from .errors import (IncompleteResponse, NotSignedIn, PersistentLLMError, SignInRequired,
                     TemporarilyUnavailable, UnsupportedRequest, UsageLimitReached)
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
  fetch_page's `find` to jump to the relevant part of a long page or PDF. Always pass `why`
  to fetch_page: one short line on why this page matters for the task.
- Some sites block the reader and need a person to open them. When fetch_page says a page is
  waiting for the person, do not request it again; keep researching other sources. Pages the
  person opened are listed in a later round and can be read with fetch_page like any other page
  (`find` and `start` work).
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
(listed under "Sources read"), how each was read (fast reader, browser, or opened by you),
and which came only from search results. Also list any pages that were never read."""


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
    _function("fetch_page", "Read a web page, PDF or forum thread as text. Long pages come in parts. "
                            "Include why: one short line on why this page matters.", {
        "url": {"type": "string"},
        "why": {"type": "string", "description": "Why this page matters for the task (one short line)."},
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


def _with_full(tool: dict[str, Any]) -> dict[str, Any]:
    """fetch_page as offered when a helper model reads long pages."""
    params = tool["parameters"]
    return {**tool, "description": tool["description"] + (
                " A helper model reads long pages for you and returns facts with exact quotes, so say in "
                "why what to look for. Use find or full=true to check the original text."),
            "parameters": {**params, "properties": {**params["properties"], "full": {
                "type": "boolean", "description": "True to read the page text yourself, without the helper."}}}}


HELPER_TOOLS = [_with_full(t) if t["name"] == "fetch_page" else t for t in TOOLS]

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
                 wait_on_limit: bool = True, fetcher: Any | None = None,
                 inbox: Any | None = None):
        self.task = task
        self.respond = respond
        self.on_event = on_event
        self.sleep = sleep
        self.clock = clock
        self.wait_on_limit = wait_on_limit
        self._round_gain = 0
        self._round_finished: T.Assessment | None = None
        self._fetcher = fetcher
        self.inbox = inbox
        self._offered: set[str] = set()   # opened pages a round has already been told about
        self._hard_stop = False
        self._review_ok = False
        self._verdict: dict[str, Any] | None = None
        self._helper_off = False   # the helper model was refused, so don't try it again this run

    # ================================================================ inbox

    def _inbox_lock(self) -> Any:
        lock = getattr(self.inbox, "lock", None)
        return lock if lock is not None else nullcontext()

    def _sync_external_skips(self) -> None:
        """Pick up pages skipped with `persistentllm needs ID --skip N` while this task runs."""
        task = self.task
        urls = task.external_skips()
        if not urls:
            return
        changed: list[str] = []
        for entry in task.waiting:
            if entry.status == T.PAGE_WAITING and any(urls_match(entry.url, u) for u in urls):
                entry.status = T.PAGE_SKIPPED
                changed.append(entry.url)
        if changed:
            task.save()
            task.log("needs_skipped_applied", urls=changed)

    def _drain_inbox(self) -> None:
        """Move pages captured by the extension onto the task. Safe to call often."""
        self._sync_external_skips()
        if self.inbox is None:
            return
        task = self.task
        try:
            delivered = self.inbox.drain(task)
        except Exception as exc:  # noqa: BLE001 - a bad arrival must not sink a research run
            task.log("inbox_error", error=str(exc))
            return
        for entry in delivered or []:
            url = entry.final_url or entry.url
            self.on_event(f"Got a page from your browser: {entry.title or url}")
            self.on_event(f"  It is ready to read in the next research round: {url}")

    def _unread_arrivals(self) -> bool:
        """Pages the person opened that no round has been offered yet."""
        return any(w.page_id not in self._offered for w in self.task.waiting_pages(T.PAGE_ARRIVED))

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
                self._drain_inbox()
                reason = self.stop_reason()
                if reason and not self._hard_stop and self._unread_arrivals():
                    self.on_event("Reading the pages you opened before finishing.")
                    reason = ""
                if reason and not self._hard_stop and task.reviews < self.max_reviews():
                    if not self._guarded(self.review):
                        self._drain_inbox()
                        return task
                    self._drain_inbox()
                    if not self._review_ok or self._unread_arrivals():
                        continue
                if reason:
                    break
                if not self._guarded(self.run_round):
                    self._drain_inbox()
                    return task  # paused on a limit, without waiting
            self._drain_inbox()
            task.stop_reason = reason
            task.log("stop", reason=reason)
            waiting_now = task.waiting_pages(T.PAGE_WAITING)
            if waiting_now:
                preview = "; ".join(w.url for w in waiting_now[:3])
                more = f" (+{len(waiting_now) - 3} more)" if len(waiting_now) > 3 else ""
                self.on_event(f"Note: {len(waiting_now)} page(s) are still waiting for you and were "
                              f"not read: {preview}{more}")
                self.on_event(f"  See them with: persistentllm needs {task.id}")
                task.log("finished_with_waiting", count=len(waiting_now),
                         urls=[w.url for w in waiting_now])
            self.on_event(f"Stopping: {reason}. Writing the report...")
            if not self._guarded(self.write_report):
                return task
            task.status = T.FINISHED
            task.save()
            self.on_event(f"Done. Report: {task.folder / 'report.md'}")
            return task
        except KeyboardInterrupt:
            self._drain_inbox()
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
        self._drain_inbox()
        task = self.task
        number = task.rounds + 1
        self._round_gain = 0
        self._round_finished = None
        started = self.clock()
        self._offered.update(w.page_id for w in task.waiting_pages(T.PAGE_ARRIVED))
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

    def _ask(self, helper: bool = False, **request: Any) -> Any:
        """Send one request and save how many tokens it used."""
        result = self.respond(**request)
        used = self.task.add_usage(result.usage, helper=helper)
        if used:
            self.task.log("tokens", model=request.get("model"), helper=helper, **used)
            self.task.save()
        return result

    def _call(self, convo: list[dict[str, Any]]) -> Any:
        task = self.task
        own_tools = HELPER_TOOLS if self._helper_on() else TOOLS
        tools = list(own_tools) + ([{"type": "web_search"}] if task.web_search else [])
        task.requests += 1
        try:
            return self._ask(model=task.model, instructions=WORKER_INSTRUCTIONS, input=convo, tools=tools)
        except UnsupportedRequest as exc:
            if task.web_search:
                task.web_search = False
                task.log("web_search_disabled", error=str(exc))
                self.on_event("  (built-in web search isn't allowed here; continuing without it)")
                task.requests += 1
                return self._ask(model=task.model, instructions=WORKER_INSTRUCTIONS, input=convo,
                                 tools=list(own_tools))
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
        arrived = task.waiting_pages(T.PAGE_ARRIVED)
        if arrived:
            lines = []
            for w in arrived:
                url = w.final_url or w.url
                note = f" (requested as {w.url})" if w.final_url and w.final_url != w.url else ""
                lines.append(f"- {url}{note} — {w.title or 'untitled'}; why: {w.why}")
            parts.append("# Pages opened by you (ready to read)\n"
                         "The person opened these in their browser. Read them now with fetch_page, "
                         "exactly like any other page (find= and start= work):\n" + "\n".join(lines))
        waiting = task.waiting_pages(T.PAGE_WAITING)
        if waiting:
            parts.append("# Pages waiting for the person (not available yet)\n"
                         "Do not call fetch_page for these again; continue with other sources. "
                         "You will be told when they arrive.\n"
                         + "\n".join(f"- {w.url} — {w.why}" for w in waiting))
        skipped = task.waiting_pages(T.PAGE_SKIPPED)
        if skipped:
            parts.append("# Pages the person skipped (not available)\nDo not call fetch_page for these.\n"
                         + "\n".join(f"- {w.url} — {w.why}" for w in skipped))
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
        why = str(args.get("why", "") or "").strip()
        if not url:
            return "Error: url is required."
        self._drain_inbox()
        with self._inbox_lock():
            existing = task.find_waiting(url)
            if existing is not None and existing.status in (T.PAGE_ARRIVED, T.PAGE_READ):
                return self._serve_delivered(existing, args)
            if existing is not None and existing.status == T.PAGE_WAITING:
                task.touch_waiting(existing, why)
                task.save()
                task.log("needs_you_again", url=existing.url, requests=existing.requests)
                return (f"{url} is still waiting for the person to open it; it is on the needs-you "
                        f"list ({existing.why}). Continue with other sources; you'll be told when the "
                        "page arrives.")
            if existing is not None and existing.status == T.PAGE_SKIPPED:
                return f"{url} was skipped by the person, so it isn't available. Continue with other sources."
        if self._fetcher is None:
            self._fetcher = Fetcher()
        try:
            page = self._fetcher.get(url, pages=args.get("pages"))
        except BlockedError as exc:
            return self._needs_you(url, why, exc)
        except FetchError as exc:
            task.add_source(T.Source(url=url, fetched_at=self.clock(), ok=False, error=str(exc)))
            task.save()
            task.log("fetch_failed", url=url, error=str(exc))
            return f"Couldn't read {url}: {exc} Try another source."
        via = getattr(page, "via", "") or T.VIA_FAST
        with self._inbox_lock():
            task.add_source(T.Source(url=page.url, title=page.title, kind=page.kind,
                                     fetched_at=self.clock(), chars=len(page.text), via=via))
            task.save()
        task.log("fetch", url=page.url, kind=page.kind, chars=len(page.text), via=via)
        return self._present(page, args, why)

    # ---------------------------------------------------------------- helper model

    def _helper_on(self) -> bool:
        return bool(self.task.helper_model) and not self._helper_off

    def _present(self, page: Page, args: dict[str, Any], why: str) -> str:
        """The page as the main model sees it: the helper's facts for a long page, else its text."""
        wants_text = bool(args.get("full") or args.get("find") or args.get("start"))
        if self._helper_on() and not wants_text and len(page.text) >= H.MIN_PAGE_CHARS:
            text = self._helper_read(page, why)
            if text:
                return text
        return render(page, find=args.get("find"), start=args.get("start") or 0)

    def _helper_read(self, page: Page, why: str) -> str:
        """Facts from the helper model, or "" if the main model should read the page itself."""
        task = self.task
        needed = len(H.split_parts(page.text)[0])
        if task.requests + needed >= task.scope.max_requests:
            return ""   # keep the last requests for the main model

        def ask(**request: Any) -> Any:
            task.requests += 1
            task.helper_requests += 1
            return self._ask(helper=True, model=task.helper_model, **request)

        try:
            reading = H.read_page(ask, page, task.goal, why, [i.text for i in task.open_items()[:15]])
        except (UsageLimitReached, TemporarilyUnavailable, SignInRequired, NotSignedIn):
            raise   # the main model would fail too; the engine waits and repeats the round
        except (H.HelperFailed, IncompleteResponse) as exc:
            task.log("helper_failed", url=page.url, error=str(exc))
            return ""
        except PersistentLLMError as exc:
            self._helper_off = True
            task.log("helper_off", model=task.helper_model, error=str(exc))
            self.on_event(f"  (helper model {task.helper_model} was refused: {exc} "
                          "The main model will read pages itself.)")
            return ""
        partly = ("" if reading.chars_read >= len(page.text) else
                  f", first {reading.chars_read:,} of {len(page.text):,} characters")
        for source in task.sources:
            if source.url == page.url:
                source.helper = f"facts picked out by helper model {task.helper_model}{partly}"
        task.save()
        task.log("helper_read", url=page.url, requests=needed, facts=len(reading.facts),
                 dropped=reading.dropped, chars=reading.chars_read,
                 result=[{"fact": f, "quote": q} for f, q in reading.facts])
        return H.render_reading(page, reading)

    def _default_why(self) -> str:
        open_items = self.task.open_items()
        if open_items:
            text = open_items[0].text.strip()
            if len(text) > 160:
                text = text[:157] + "..."
            return f"Needed to answer {open_items[0].id}: {text}"
        return f"Requested in research round {self.task.rounds + 1}"

    def _needs_you(self, url: str, why: str, exc: BlockedError) -> str:
        task = self.task
        why_text = why or self._default_why()
        with self._inbox_lock():
            entry, added = task.add_waiting(url, why_text, error=str(exc), round=task.rounds + 1,
                                            now=self.clock())
            if entry is None:
                task.log("needs_you_full", url=url, error=str(exc))
                return (f"Couldn't read {url}: {exc} The needs-you list already has "
                        f"{T.MAX_WAITING_PAGES} waiting pages, so this one wasn't added. "
                        "Continue with other sources.")
            task.save()
        task.log("needs_you", url=url, why=entry.why, error=str(exc), added=added,
                 requests=entry.requests)
        if added:
            count = len(task.waiting_pages(T.PAGE_WAITING))
            self.on_event(f"Needs you ({count} waiting): {url} — {entry.why}")
            if count == 1:
                self.on_event("  Open it in your Chrome, pass any check, then send it with the "
                              f"extension. See the list with: persistentllm needs {task.id}")
        return (f"Couldn't read {url}: {exc} A person needs to open this page. It is on the "
                f"needs-you list (why: {entry.why}). Continue with other sources; do not call "
                "fetch_page for this URL again. You will be told when it arrives.")

    def _serve_delivered(self, entry: T.WaitingPage, args: dict[str, Any]) -> str:
        task = self.task
        data = task.delivered_page(entry)
        if not data:
            return f"Couldn't open the saved copy of {entry.url}; the file is missing."
        url = data.get("url") or entry.final_url or entry.url
        page = Page(url=url, title=data.get("title", "") or entry.title, kind="html",
                    text=data.get("text", ""), via=T.VIA_USER)
        entry.status = T.PAGE_READ
        task.add_source(T.Source(url=page.url, title=page.title, kind="html", fetched_at=self.clock(),
                                 chars=len(page.text), via=T.VIA_USER))
        task.save()
        task.log("fetch", url=page.url, kind="html", chars=len(page.text), via="user",
                 from_waiting=entry.url)
        return self._present(page, args, entry.why)

    # ================================================================ review

    def review(self) -> None:
        """A skeptic pass before stopping. Sets self._review_ok; gaps become new work items."""
        self._drain_inbox()
        task = self.task
        self._verdict = None
        before = len(task.items)
        brief = self._state_brief(include_open=True)
        convo: list[dict[str, Any]] = [{"role": "user", "content": brief}]
        tools = [t for t in TOOLS if t["name"] == "add_work_items"] + REVIEW_TOOLS
        for _ in range(MAX_REVIEW_CALLS):
            task.requests += 1
            result = self._ask(model=task.model, instructions=REVIEW_INSTRUCTIONS, input=convo, tools=tools)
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
        read = "\n".join(f"- {x.url} ({x.kind}, read with {T.via_label(x.via)}"
                         f"{'; ' + x.helper if x.helper else ''})"
                         for x in task.sources if x.ok) or "(none)"
        unread: list[str] = []
        for w in task.ordered_waiting():
            if w.status == T.PAGE_WAITING:
                unread.append(f"- {w.url} — waiting for the person (not read): {w.why}")
            elif w.status == T.PAGE_SKIPPED:
                unread.append(f"- {w.url} — skipped by the person (not read): {w.why}")
            elif w.status == T.PAGE_ARRIVED:
                unread.append(f"- {w.final_url or w.url} — opened by you, not read yet: {w.why}")
        for x in task.sources:
            if not x.ok:
                unread.append(f"- {x.url} — could not be read: {x.error or 'error'}")
        unread_text = "\n".join(unread) or "(none)"
        return (f"# Task\n{task.goal}\n\n# Scope\n{task.scope.describe()}\n\n"
                + (f"# Worker's last self-assessment\nConfidence {last.confidence:.0%}. Gaps: "
                   f"{'; '.join(last.gaps) or 'none'}\n\n" if last else "")
                + f"# Questions\n{items or '(none)'}\n\n# Sources read\n{read}\n\n"
                f"# Pages not read\n{unread_text}\n\n"
                f"# Findings\n{self._findings_text(120_000)}")

    # ================================================================ report

    def _report_pages_section(self) -> str:
        """A plain-text record of how each page was read and which pages were never read."""
        task = self.task
        read = [x for x in task.sources if x.ok]
        unread: list[str] = []
        for w in task.ordered_waiting():
            if w.status == T.PAGE_WAITING:
                unread.append(f"- {w.url} — still waiting for you (not read): {w.why}")
            elif w.status == T.PAGE_SKIPPED:
                unread.append(f"- {w.url} — skipped by you (not read): {w.why}")
            elif w.status == T.PAGE_ARRIVED:
                unread.append(f"- {w.final_url or w.url} — opened by you, but not read before the "
                              "task ended")
        for x in task.sources:
            if not x.ok:
                unread.append(f"- {x.url} — could not be read: {x.error or 'error'}")
        lines: list[str] = []
        if read:
            lines.append("## How sources were read")
            lines.extend(f"- {x.url} — {x.helper or 'read in full'} "
                         f"({T.via_label(x.via)})" for x in read)
        if unread:
            if lines:
                lines.append("")
            lines.append("## Pages not read")
            lines.extend(unread)
        still_waiting = task.waiting_pages(T.PAGE_WAITING)
        if still_waiting:
            lines.append("")
            lines.append(f"_Note: {len(still_waiting)} page(s) were still waiting for you when the "
                         "task finished and were not read._")
        return "\n".join(lines)

    def write_report(self) -> None:
        self._drain_inbox()
        task = self.task
        brief = f"# Why work stopped\n{task.stop_reason}\n\n" + self._state_brief(include_open=True)
        task.requests += 1
        result = self._ask(model=task.model, instructions=REPORT_INSTRUCTIONS, input=brief)
        read = sum(1 for x in task.sources if x.ok)
        stats = (f"\n\n---\n_PersistentLLM: {task.rounds} rounds, {task.requests} requests, "
                 f"{task.active_seconds / 60:.0f} min of work, {len(task.findings)} findings, "
                 f"{read} sources read, {task.reviews} reviews. "
                 f"Tokens: {task.tokens_text()}. "
                 f"Stopped because {task.stop_reason}._\n")
        body = result.text.strip()
        extra = self._report_pages_section()
        if extra:
            body += "\n\n---\n\n" + extra
        # utf-8-sig adds a byte-order mark so Windows PowerShell 5.1 and Notepad show dashes and
        # quotes correctly instead of "â€”".
        (task.folder / "report.md").write_text(body + stats, encoding="utf-8-sig")
        task.log("report_written", chars=len(result.text))


def start_task(goal: str, scope: Any, model: str, web_search: bool = True,
               helper_model: str = "") -> T.Task:
    task = T.Task(id=T.new_task_id(goal), goal=goal, scope=scope, model=model, web_search=web_search,
                  helper_model=helper_model)
    task.save()
    task.log("created", goal=goal, scope=scope.to_dict())
    return task


__all__ = ["Engine", "start_task", "TOOLS", "PersistentLLMError"]
