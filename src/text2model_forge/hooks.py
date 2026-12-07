"""Typed run hooks (docs/plan.md N.4 item 3): events the coordinator records, and the code that runs on them.

Every event goes through ``StudioStore.event``; after it is written, ``dispatch`` maps it to one of the hook kinds
below and runs that kind's handlers. Hooks are code: they read the run, collect evidence and append events of their
own. They never approve a gate, change a stage or run a command (the §2.8 rule), and a handler that fails is
recorded (``hook_failed``), never raised into the run.

| hook | recorded today as | handlers |
| --- | --- | --- |
| ``intent_compiled`` | ``intent_compiled`` | |
| ``candidate_selected`` | ``candidate_selected`` | ``continuity``; ``capture_anchors`` runs inline at D1/D2 |
| ``stage_completed`` | ``automatic_gate_passed`` | ``continuity`` |
| ``check_failed`` | ``automatic_gate_rejected`` | ``continuity`` |
| ``repair_applied`` | ``automatic_retry_scheduled``, ``stage_overrides_applied`` | ``budget_guard`` |
| ``repair_verified`` | ``repair_verified`` | ``continuity`` |
| ``run_resumed`` | not yet recorded (the resume path is the drive loop's, see AGENTS.md) | |
| ``run_finished`` | ``run_completed`` | ``continuity`` |

``write_dossier`` needs no handler: the store writes ``dossier.json`` after every save. ``measure_surface`` runs
inline in D8, which owns the judge it needs.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Literal

from pydantic import Field

from .schemas import StrictModel

HookKind = Literal["intent_compiled", "candidate_selected", "stage_completed", "check_failed", "repair_applied",
                   "repair_verified", "run_resumed", "run_finished"]
RECORDED_AS: dict[str, str] = {
    "intent_compiled": "intent_compiled", "candidate_selected": "candidate_selected",
    "automatic_gate_passed": "stage_completed", "automatic_gate_rejected": "check_failed",
    "automatic_retry_scheduled": "repair_applied", "stage_overrides_applied": "repair_applied",
    "repair_verified": "repair_verified", "run_resumed": "run_resumed", "run_completed": "run_finished",
}
# Events the handlers write; never dispatched again, so a handler cannot trigger itself.
HOOK_OUTPUTS = {"continuity_findings", "repair_budget_exhausted", "hook_failed"}


class HookEvent(StrictModel):
    kind: HookKind
    recorded_as: str
    run_id: str
    stage_id: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


Handler = Callable[[Any, Any, HookEvent], None]          # (store, run, event)


def _finding_key(finding: dict) -> tuple:
    return (finding.get("requirement_id"), finding.get("kind"), finding.get("owner"))


def continuity(store, run, event: HookEvent) -> None:
    """Record the dossier's continuity findings when they change: new regressions or gaps, and resolved ones."""
    from .dossier import build_dossier

    findings = [item.model_dump(mode="json") for item in build_dossier(run).findings]
    previous = next((record["payload"].get("findings", []) for record in reversed(store.read_events(run.run_id))
                     if record.get("event_type") == "continuity_findings"), [])
    now, before = {_finding_key(f) for f in findings}, {_finding_key(f) for f in previous}
    if now == before:
        return
    store.event(run, "continuity_findings", {
        "after": event.kind, "findings": findings,
        "new": [f for f in findings if _finding_key(f) not in before],
        "resolved": [f for f in previous if _finding_key(f) not in now]})


def budget_guard(store, run, event: HookEvent) -> None:
    """Record, once, that the run's repairs are used up; the autonomy rules already refuse further repairs."""
    limit = int(getattr(run.optimizer, "max_attempts", 0) or 0)
    used = len(getattr(run, "repairs", []) or [])
    if limit and used >= limit and not any(record.get("event_type") == "repair_budget_exhausted"
                                           for record in store.read_events(run.run_id)):
        store.event(run, "repair_budget_exhausted", {"used": used, "limit": limit, "after": event.recorded_as})


HANDLERS: dict[str, list[Handler]] = {
    "candidate_selected": [continuity], "stage_completed": [continuity], "check_failed": [continuity],
    "repair_applied": [budget_guard], "repair_verified": [continuity], "run_finished": [continuity],
}


def dispatch(store, run, event_type: str, payload: dict[str, Any]) -> HookEvent | None:
    """Run the handlers of the hook ``event_type`` is recorded as; returns the hook event, or None."""
    kind = RECORDED_AS.get(event_type)
    if kind is None or event_type in HOOK_OUTPUTS:
        return None
    event = HookEvent(kind=kind, recorded_as=event_type, run_id=run.run_id,
                      stage_id=str(payload.get("stage_id", "") or getattr(run, "current_stage", "")), payload=payload)
    for handler in HANDLERS.get(kind, []):
        try:
            handler(store, run, event)
        except Exception as error:  # a hook collects evidence; it must never break the run it watches
            logging.getLogger(__name__).exception("hook %s failed on %s", handler.__name__, event_type)
            try:
                store.event(run, "hook_failed", {"hook": handler.__name__, "on": event_type, "error": str(error)[:300]})
            except Exception:
                pass
    return event
