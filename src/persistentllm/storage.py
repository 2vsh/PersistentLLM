"""Where PersistentLLM keeps its files on your computer.

Everything lives in one folder per user:
  - macOS:   ~/Library/Application Support/PersistentLLM
  - Windows: %APPDATA%\\PersistentLLM
  - Linux:   $XDG_CONFIG_HOME/persistentllm (or ~/.config/persistentllm)

Set PERSISTENTLLM_HOME to use a different folder.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any


def app_dir() -> Path:
    override = os.environ.get("PERSISTENTLLM_HOME")
    if override:
        path = Path(override)
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Application Support" / "PersistentLLM"
    elif os.name == "nt":
        path = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "PersistentLLM"
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
        path = Path(base) / "persistentllm"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_private_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically, readable only by the current user where the OS allows it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def host_id() -> str:
    """A stable, opaque id for this computer, created once and reused.

    OpenAI asks for a stable `ext_agent_host_id` per host, formatted as a
    UUID URN (`urn:uuid:...`); other formats are rejected at sign-in. It is
    not a secret.
    """
    path = app_dir() / "host.json"
    data = read_json(path) or {}
    value = data.get("ext_agent_host_id", "")
    if _is_uuid_urn(value):
        return value
    value = uuid.uuid4().urn  # "urn:uuid:<uuid4>"
    write_private_json(path, {"ext_agent_host_id": value})
    return value


def _is_uuid_urn(value: str) -> bool:
    if not value.startswith("urn:uuid:"):
        return False
    try:
        uuid.UUID(value[len("urn:uuid:"):])
    except ValueError:
        return False
    return True
