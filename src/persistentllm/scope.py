"""How long a task keeps going, and when it should stop.

A scope comes from two places, and both are optional:
  - settings: --hours, --max-requests, --until, --confidence
  - plain words: "keep going until you're very sure", "5 hours max",
    "stop when you stop finding new things"

The model reads the plain words and turns them into the same settings.
Explicit settings always win over what the model inferred.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any

# Stop rules. A task stops at the first one that applies, plus hard limits.
CONFIDENT = "confident"        # stop once the model is confident it's complete
DIMINISHING = "diminishing"    # stop when new work stops turning up anything new
TIME = "time"                  # use the whole time budget
STOP_RULES = (CONFIDENT, DIMINISHING, TIME)


@dataclass
class Scope:
    stop_rules: list[str] = field(default_factory=lambda: [CONFIDENT, DIMINISHING])
    confidence: float = 0.9          # 0-1 target for the "confident" rule
    max_hours: float = 3.0           # active working time (waiting on limits doesn't count)
    max_requests: int = 400          # hard cap on model requests
    min_rounds: int = 3              # never stop before this many work rounds
    stale_rounds: int = 3            # rounds with little new before "diminishing" stops
    depth: str = "thorough"          # quick | thorough | exhaustive
    notes: str = ""                  # the scope in the model's own words, shown to the worker
    source_text: str = ""            # what the person typed about scope

    def describe(self) -> str:
        rules = {CONFIDENT: f"confident it's complete (>= {self.confidence:.0%})",
                 DIMINISHING: f"{self.stale_rounds} rounds in a row find little new",
                 TIME: "the time budget is used"}
        stop = " or ".join(rules[r] for r in self.stop_rules if r in rules) or "the time budget is used"
        text = (f"Depth: {self.depth}. Stop when {stop}. Hard limits: {self.max_hours:g} h of work, "
                f"{self.max_requests} requests. At least {self.min_rounds} rounds.")
        return f"{text} {self.notes}".strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scope":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names}).validated()

    def validated(self) -> "Scope":
        self.stop_rules = [r for r in self.stop_rules if r in STOP_RULES] or [CONFIDENT, DIMINISHING]
        self.confidence = min(max(float(self.confidence), 0.5), 0.99)
        self.max_hours = min(max(float(self.max_hours), 0.05), 72.0)
        self.max_requests = min(max(int(self.max_requests), 5), 10000)
        self.min_rounds = min(max(int(self.min_rounds), 1), 50)
        self.stale_rounds = min(max(int(self.stale_rounds), 2), 20)
        if self.depth not in ("quick", "thorough", "exhaustive"):
            self.depth = "thorough"
        return self


SCOPE_INSTRUCTIONS = """You turn a person's description of a task's scope into settings.
Read the task and any scope text. Decide what they mean, including implied meaning
(for example "be exhaustive" implies a high confidence target and a longer budget;
"quick look" implies depth quick, a short budget and few rounds; "5 hours" sets max_hours 5;
"until returns decline" means the diminishing rule; "until you're very certain" means the
confident rule with confidence about 0.95; "use the whole time" means the time rule).
If they say nothing about scope, pick sensible settings for the task's size.

Reply with ONLY a JSON object with these keys:
  stop_rules: list of "confident", "diminishing", "time"
  confidence: number 0.5-0.99
  max_hours: number
  max_requests: integer (a request is one model call; a thorough hour uses about 60-120)
  min_rounds: integer
  stale_rounds: integer
  depth: "quick" | "thorough" | "exhaustive"
  notes: one or two sentences, addressed to the worker, restating what the person wants
         from this scope in plain words (what "done" means, anything to prioritize)."""


def extract_json(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of a model reply (tolerates code fences and chatter)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    for c in candidates:
        try:
            value = json.loads(c)
            if isinstance(value, dict):
                return value
        except ValueError:
            continue
    return None


def interpret(goal: str, scope_text: str, overrides: dict[str, Any], respond: Any, model: str) -> Scope:
    """Build a Scope from plain words (via the model) and explicit overrides.

    `respond` is PlanClient.respond (or a stand-in in tests).
    """
    inferred: dict[str, Any] = {}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    prompt = f"Task:\n{goal}\n\nScope text from the person:\n{scope_text or '(none)'}"
    try:
        result = respond(model=model, instructions=SCOPE_INSTRUCTIONS, input=prompt)
        inferred = extract_json(result.text) or {}
    except Exception:  # noqa: BLE001 - scope inference is best-effort; defaults are fine
        inferred = {}
    data = {**Scope().to_dict(), **inferred, **overrides}
    data["source_text"] = scope_text
    if isinstance(data.get("stop_rules"), str):
        data["stop_rules"] = [data["stop_rules"]]
    try:
        return Scope.from_dict(data)
    except (TypeError, ValueError):
        return Scope.from_dict({**Scope().to_dict(), **overrides, "source_text": scope_text})
