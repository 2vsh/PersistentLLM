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
from .scope import Scope

# Task statuses
RUNNING = "running"
WAITING = "waiting_for_limit"   # paused on a ChatGPT usage limit; resumes later
STOPPED = "stopped"             # you stopped it; resume any time
FINISHED = "finished"
FAILED = "failed"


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

    # ---------------------------------------------------------------- helpers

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
                    self.sources[i] = source
                return
        self.sources.append(source)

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
        data["items"] = [WorkItem(**i) for i in data.get("items", [])]
        data["findings"] = [Finding(**f) for f in data.get("findings", [])]
        data["assessments"] = [Assessment(**a) for a in data.get("assessments", [])]
        data["sources"] = [Source(**x) for x in data.get("sources", [])]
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
