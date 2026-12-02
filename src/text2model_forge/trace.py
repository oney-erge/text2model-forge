"""Per-run timing trace: one JSON line per timed step, so every second of a run can be accounted for.

A run's trace lives at ``<run>/trace.jsonl``; model calls keep their prompts and raw answers beside it in
``<run>/llm/``. The coordinator activates a run's trace around its drive loop; code anywhere below records with
``span()`` or ``record()``, which do nothing when no trace is active. Subprocess adapters inherit the trace through
``child_environment()``. Blender scripts cannot import this package, so they print ``TEXT2MODEL_FORGE_TRACE {json}``
lines that the parent picks up with ``record_marked_lines()``.

Tracing never changes behaviour: a failure to write is swallowed.
"""
from __future__ import annotations

import contextvars
import functools
import hashlib
import itertools
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ENV_PATH = "TEXT2MODEL_FORGE_TRACE"
ENV_PARENT = "TEXT2MODEL_FORGE_TRACE_PARENT"
MARKER = "TEXT2MODEL_FORGE_TRACE "

_active: contextvars.ContextVar["Trace | None"] = contextvars.ContextVar("text2model_trace", default=None)
_parent: contextvars.ContextVar[str | None] = contextvars.ContextVar("text2model_trace_parent", default=None)
_ids = itertools.count(1)
_calls = itertools.count(1)
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Trace:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with _locks_guard:
            self._lock = _locks.setdefault(str(self.path), threading.Lock())

    def write(self, record: dict[str, Any]) -> None:
        try:
            line = json.dumps(record, default=str, separators=(",", ":"))
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
        except (OSError, TypeError, ValueError):
            pass

    def next_llm_path(self) -> Path:
        # Judging runs in parallel and runs are resumed, so a name counted from the folder's files collided: 195 calls
        # once left 184 files, two of them unreadable. Time, process, counter and a random tail never repeat, and the
        # names still sort in the order the calls were made.
        folder = self.path.parent / "llm"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{time.time_ns() // 1_000_000:013d}-{os.getpid()}-{next(_calls):05d}-{uuid.uuid4().hex[:6]}.json"


def current() -> Trace | None:
    trace = _active.get()
    if trace is not None:
        return trace
    path = os.environ.get(ENV_PATH)
    return Trace(Path(path)) if path else None


def _parent_id() -> str | None:
    return _parent.get() or os.environ.get(ENV_PARENT) or None


@contextmanager
def activate(path: Path) -> Iterator[Trace]:
    trace = Trace(path)
    token = _active.set(trace)
    try:
        yield trace
    finally:
        _active.reset(token)


@contextmanager
def span(kind: str, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
    """Time a step. The yielded dict collects attributes learned while it runs."""
    trace = current()
    if trace is None:
        yield {}
        return
    identifier = f"{os.getpid()}-{next(_ids)}"
    extra: dict[str, Any] = {}
    parent = _parent_id()
    token = _parent.set(identifier)
    started_at, started = _now(), time.perf_counter()
    status, error = "ok", None
    try:
        yield extra
    except BaseException as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"[:500]
        raise
    finally:
        _parent.reset(token)
        record: dict[str, Any] = {
            "id": identifier, "parent": parent, "kind": kind, "name": name, "started_at": started_at,
            "seconds": round(time.perf_counter() - started, 4), "status": status, **attrs, **extra,
        }
        if error:
            record["error"] = error
        trace.write(record)


def timed(kind: str, name: str):
    """Decorator form of ``span`` for helpers worth seeing in a run's timing."""
    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            with span(kind, name):
                return function(*args, **kwargs)
        return wrapper
    return decorate


def record(kind: str, name: str, seconds: float, **attrs: Any) -> None:
    """A step timed by someone else (a Blender render, a ComfyUI node)."""
    trace = current()
    if trace is None:
        return
    trace.write({
        "id": f"{os.getpid()}-{next(_ids)}", "parent": _parent_id(), "kind": kind, "name": name,
        "started_at": _now(), "seconds": round(float(seconds), 4), "status": "ok", **attrs,
    })


def record_marked_lines(output: str) -> int:
    """Pick up the ``TEXT2MODEL_FORGE_TRACE {...}`` lines a Blender script printed."""
    count = 0
    for line in (output or "").splitlines():
        position = line.find(MARKER)
        if position < 0:
            continue
        try:
            data = json.loads(line[position + len(MARKER):])
            record(str(data.pop("kind", "blender")), str(data.pop("name", "step")), float(data.pop("seconds", 0)), **data)
            count += 1
        except (ValueError, TypeError, AttributeError):
            continue
    return count


def child_environment(base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for a subprocess that should append to the active trace."""
    environment = dict(os.environ if base is None else base)
    trace = _active.get()
    if trace is not None:
        environment[ENV_PATH] = str(trace.path)
        parent = _parent.get()
        if parent:
            environment[ENV_PARENT] = parent
    return environment


_COMFY_KEYS = ("steps", "cfg", "width", "height", "octree_resolution", "denoise", "batch_size",
               "ckpt_name", "unet_name", "sampler_name", "resolution")


def comfy_workflow_summary(workflow: dict[str, Any]) -> dict[str, Any]:
    """The nodes and the settings that decide how long a ComfyUI job takes."""
    classes: dict[str, int] = {}
    settings: dict[str, Any] = {}
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        name = str(node.get("class_type", "?"))
        classes[name] = classes.get(name, 0) + 1
        for key, value in (node.get("inputs") or {}).items():
            if key in _COMFY_KEYS and not isinstance(value, list):
                settings[key] = value
    return {"nodes": classes, "settings": settings}


def comfy_history_timing(history: dict[str, Any]) -> dict[str, Any]:
    """Seconds ComfyUI itself spent executing (the rest of a wait is queueing and transfer), and cached node count."""
    stamps: dict[str, float] = {}
    cached = 0
    for message in (history.get("status") or {}).get("messages") or []:
        if not isinstance(message, (list, tuple)) or len(message) != 2 or not isinstance(message[1], dict):
            continue
        kind, data = str(message[0]), message[1]
        if "timestamp" in data:
            stamps[kind] = float(data["timestamp"]) / 1000.0
        if kind == "execution_cached":
            cached = len(data.get("nodes") or [])
    out: dict[str, Any] = {"cached_nodes": cached}
    if "execution_start" in stamps and "execution_success" in stamps:
        out["execution_seconds"] = round(stamps["execution_success"] - stamps["execution_start"], 3)
    return out


def describe_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    """Messages with every inline image replaced by its digest and size, plus the image count and payload bytes."""
    images = 0
    total = 0
    described: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            described.append({"role": message.get("role"), "content": content})
            continue
        parts: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                url = str((part.get("image_url") or {}).get("url", ""))
                images += 1
                total += len(url)
                parts.append({"type": "image", "sha256": hashlib.sha256(url.encode()).hexdigest()[:16], "bytes": len(url)})
            else:
                parts.append(part)
        described.append({"role": message.get("role"), "content": parts})
    return described, images, total


def save_llm_call(payload: dict[str, Any]) -> str | None:
    """Keep one model call (prompt, raw answers, usage) so a bad verdict can be replayed. Returns the file name."""
    trace = current()
    if trace is None:
        return None
    try:
        path = trace.next_llm_path()
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        os.replace(partial, path)  # a reader never sees half a record
        return path.name
    except OSError:
        return None
