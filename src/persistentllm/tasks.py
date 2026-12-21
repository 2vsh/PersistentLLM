"""A task's saved state. Everything is on disk so a task can stop and resume at any time.

Each task gets a folder under <data folder>/tasks/<task id>/:
  task.json   goal, scope, status, counters, the work plan and findings
  log.jsonl   one line per event (rounds, tool calls, pauses), for you to read
  report.md   the final write-up, once there is one
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import storage
from .matching import canonical_url
from .scope import Scope

# Task statuses
RUNNING = "running"
WAITING = "waiting_for_limit"   # paused on a ChatGPT usage limit; resumes later
STOPPED = "stopped"             # you stopped it; resume any time
FINISHED = "finished"
FAILED = "failed"

# How a page was read
VIA_FAST = "fast"       # the built-in httpx reader
VIA_BROWSER = "browser" # visible Chrome through Playwright
VIA_USER = "user"       # opened by you in your own Chrome, sent by the extension

VIA_LABELS = {VIA_FAST: "fast reader", VIA_BROWSER: "browser", VIA_USER: "opened by you"}


def via_label(via: str) -> str:
    return VIA_LABELS.get(via or VIA_FAST, via)


# Pages that need the person to open them ("needs you" list)
PAGE_WAITING = "waiting"
PAGE_SKIPPED = "skipped"
PAGE_ARRIVED = "arrived"   # sent by the extension, waiting for the model to read it
PAGE_READ = "read"         # the model read it with fetch_page
MAX_WAITING_PAGES = 10


@dataclass
class WorkItem:
    id: str
    text: str
    status: str = "open"        # open | done | dropped
    why: str = ""               # why it matters, or why it was closed
    parent: str = ""


@dataclass
class Finding:
    id: str
    text: str
    item: str = ""              # work item id this answers
    sources: list[str] = field(default_factory=list)
    confidence: str = "medium"  # low | medium | high
    round: int = 0


@dataclass
class Assessment:
    round: int
    confidence: float
    gaps: list[str] = field(default_factory=list)
    summary: str = ""
    done: bool = False


@dataclass
class Source:
    url: str
    title: str = ""
    kind: str = ""              # html | pdf | reddit | text | search
    fetched_at: float = 0.0
    chars: int = 0
    ok: bool = True
    error: str = ""
    via: str = ""               # fast | browser | user (how the page was read)
    helper: str = ""            # set when a helper model read it instead of the main model


@dataclass
class WaitingPage:
    url: str
    why: str = ""               # why it matters for the task
    status: str = PAGE_WAITING  # waiting | skipped | arrived | read
    error: str = ""             # why the reader couldn't open it
    round: int = 0              # research round that asked for it
    added_at: float = 0.0
    requests: int = 1           # how many times the model asked for it
    title: str = ""
    final_url: str = ""         # the address it was opened at (after redirects)
    page_id: str = ""           # saved copy: pages/<page_id>.json
    delivered_at: float = 0.0


@dataclass
class Task:
    id: str
    goal: str
    scope: Scope
    model: str
    status: str = RUNNING
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    active_seconds: float = 0.0
    requests: int = 0
    rounds: int = 0
    items: list[WorkItem] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    assessments: list[Assessment] = field(default_factory=list)
    gains: list[int] = field(default_factory=list)   # new findings + items per round
    stop_reason: str = ""
    resume_after: float = 0.0
    limit_waits: int = 0
    web_search: bool = True
    sources: list[Source] = field(default_factory=list)
    reviews: int = 0            # skeptic reviews run before stopping
    waiting: list[WaitingPage] = field(default_factory=list)   # "needs you" list
    tokens_in: int = 0          # tokens OpenAI reported; cached is part of in, reasoning of out
    tokens_cached: int = 0
    tokens_out: int = 0
    tokens_reasoning: int = 0
    token_requests: int = 0     # requests that reported their tokens
    helper_model: str = ""      # reads long pages for the main model; empty = off
    helper_requests: int = 0    # part of `requests`
    helper_tokens: int = 0      # part of the totals above

    # ---------------------------------------------------------------- helpers

    def add_usage(self, usage: Any, helper: bool = False) -> dict[str, int]:
        """Add one response's token counts. Returns them, or {} if the response had none."""
        def count(data: Any, key: str) -> int:
            value = data.get(key) if isinstance(data, dict) else None
            return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

        if not isinstance(usage, dict):
            return {}
        used = {"input": count(usage, "input_tokens"),
                "cached": count(usage.get("input_tokens_details"), "cached_tokens"),
                "output": count(usage, "output_tokens"),
                "reasoning": count(usage.get("output_tokens_details"), "reasoning_tokens")}
        if not used["input"] and not used["output"]:
            return {}
        self.tokens_in += used["input"]
        self.tokens_cached += used["cached"]
        self.tokens_out += used["output"]
        self.tokens_reasoning += used["reasoning"]
        self.token_requests += 1
        if helper:
            self.helper_tokens += used["input"] + used["output"]
        return used

    def tokens_text(self) -> str:
        """Token totals in one line, saying so when some requests didn't report theirs."""
        if not self.token_requests:
            return "not recorded"
        text = (f"{self.tokens_in + self.tokens_out:,} ({self.tokens_in:,} in, "
                f"{self.tokens_cached:,} of them cached; {self.tokens_out:,} out, "
                f"{self.tokens_reasoning:,} of them reasoning)")
        if self.helper_tokens:
            text += f"; {self.helper_tokens:,} of the total by the helper"
        if self.token_requests < self.requests:
            text += f", from {self.token_requests} of {self.requests} requests"
        return text

    @property
    def folder(self) -> Path:
        return tasks_dir() / self.id

    def open_items(self) -> list[WorkItem]:
        return [i for i in self.items if i.status == "open"]

    def item(self, item_id: str) -> WorkItem | None:
        return next((i for i in self.items if i.id == item_id), None)

    def next_item_id(self) -> str:
        return f"Q{len(self.items) + 1}"

    def next_finding_id(self) -> str:
        return f"F{len(self.findings) + 1}"

    def add_source(self, source: Source) -> None:
        for i, existing in enumerate(self.sources):
            if existing.url == source.url:
                if source.ok or not existing.ok:
                    source.helper = source.helper or existing.helper
                    self.sources[i] = source
                return
        self.sources.append(source)

    # ---------------------------------------------------------------- needs you

    def ordered_waiting(self) -> list[WaitingPage]:
        """The "needs you" list, most useful first: most requested first, then the
        order the model asked for them."""
        indexed = list(enumerate(self.waiting))
        indexed.sort(key=lambda pair: (-pair[1].requests, pair[1].round, pair[0]))
        return [w for _, w in indexed]

    def waiting_pages(self, status: str | None = None) -> list[WaitingPage]:
        return [w for w in self.ordered_waiting() if status is None or w.status == status]

    def find_waiting(self, url: str) -> WaitingPage | None:
        """Find the entry for the same page, by its listed address or the one it was opened at."""
        key = canonical_url(url)
        for w in self.waiting:
            if canonical_url(w.url) == key or (w.final_url and canonical_url(w.final_url) == key):
                return w
        return None

    def add_waiting(self, url: str, why: str, error: str = "", round: int = 0,
                    now: float = 0.0) -> tuple[WaitingPage | None, bool]:
        """Add a blocked page to the needs-you list, or bump an existing entry.

        Returns (entry or None if the list is full, was_added).
        """
        existing = self.find_waiting(url)
        if existing is not None:
            if existing.status == PAGE_WAITING:
                existing.requests += 1
                if why:
                    existing.why = why
                if error:
                    existing.error = error
            return existing, False
        if len(self.waiting_pages(PAGE_WAITING)) >= MAX_WAITING_PAGES:
            return None, False
        entry = WaitingPage(url=url, why=why, error=error, round=round, added_at=now)
        self.waiting.append(entry)
        return entry, True

    def touch_waiting(self, entry: WaitingPage, why: str = "") -> None:
        if entry.status == PAGE_WAITING:
            entry.requests += 1
            if why:
                entry.why = why

    def next_page_id(self) -> str:
        folder = self.folder / "pages"
        count = 0
        if folder.exists():
            count = sum(1 for p in folder.iterdir() if p.is_file() and p.name.startswith("page-"))
        return f"page-{count + 1}"

    def delivered_page(self, entry: WaitingPage) -> dict[str, Any] | None:
        if not entry.page_id:
            return None
        return storage.read_json(self.folder / "pages" / f"{entry.page_id}.json")

    def external_skips(self) -> list[str]:
        """Pages skipped from another process (for example `persistentllm needs ID --skip N`
        while this task is running), kept in skipped.json so a task save can't undo them."""
        data = storage.read_json(self.folder / "skipped.json") or {}
        urls = data.get("urls", [])
        if not isinstance(urls, list):
            return []
        return [str(u) for u in urls if isinstance(u, str)]

    @property
    def last_confidence(self) -> float:
        return self.assessments[-1].confidence if self.assessments else 0.0

    # ---------------------------------------------------------------- persistence

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["scope"] = self.scope.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        data = dict(data)
        data["scope"] = Scope.from_dict(data.get("scope", {}))
        data["items"] = [_from_fields(WorkItem, i) for i in data.get("items", [])]
        data["findings"] = [_from_fields(Finding, f) for f in data.get("findings", [])]
        data["assessments"] = [_from_fields(Assessment, a) for a in data.get("assessments", [])]
        data["sources"] = [_from_fields(Source, x) for x in data.get("sources", [])]
        data["waiting"] = [_from_fields(WaitingPage, w) for w in data.get("waiting", []) or []]
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self) -> None:
        self.updated_at = time.time()
        storage.write_private_json(self.folder / "task.json", self.to_dict())

    def log(self, event: str, **data: Any) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"t": round(time.time(), 3), "event": event, **data}, ensure_ascii=False)
        with open(self.folder / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _from_fields(cls: type, data: dict[str, Any]) -> Any:
    """Build a dataclass from saved JSON, ignoring unknown keys and filling missing ones."""
    known = cls.__dataclass_fields__
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object for {cls.__name__}")
    return cls(**{k: v for k, v in data.items() if k in known})


def tasks_dir() -> Path:
    path = storage.app_dir() / "tasks"
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_task_id(goal: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", goal.lower()).strip("-")[:40].rstrip("-") or "task"
    return f"{stamp}-{slug}"


def load_task(task_id: str) -> Task:
    path = tasks_dir() / task_id / "task.json"
    data = storage.read_json(path)
    if data is None:
        matches = [p.name for p in tasks_dir().iterdir() if p.name.startswith(task_id)]
        if len(matches) == 1:
            data = storage.read_json(tasks_dir() / matches[0] / "task.json")
    if data is None:
        raise FileNotFoundError(f"No task named {task_id}. Run `persistentllm tasks` to list them.")
    return Task.from_dict(data)


def list_tasks() -> list[Task]:
    out = []
    for folder in sorted(tasks_dir().iterdir(), reverse=True):
        data = storage.read_json(folder / "task.json")
        if data:
            try:
                out.append(Task.from_dict(data))
            except (TypeError, ValueError):
                continue
    return out
