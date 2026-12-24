"""Typed run hooks (docs/plan.md N.4 item 3): recorded events map to hooks; handlers only append events."""

from pathlib import Path

from text2model_forge import hooks
from text2model_forge.requirements import Requirement, RequirementResult
from text2model_forge.studio_store import StudioStore


def _events(store: StudioStore, run, kind: str) -> list[dict]:
    return [record for record in store.read_events(run.run_id) if record["event_type"] == kind]


def _run_with_a_shield(store: StudioStore):
    run = store.create("hooks", "a blue shield")
    run.requirements = [Requirement(id="req_color_shield_blue", kind="color", text="blue shield", subject="shield",
                                    value="blue")]
    concept = run.stage("D1")
    concept.state, concept.iteration = "approved", 1
    concept.requirement_results = [RequirementResult(requirement_id="req_color_shield_blue", stage_id="D1",
                                                     result="pass", iteration=1)]
    store.save(run)
    return run


def test_recorded_events_map_to_typed_hooks_and_handler_output_never_dispatches_again() -> None:
    assert hooks.RECORDED_AS["automatic_gate_passed"] == "stage_completed"
    assert hooks.RECORDED_AS["automatic_gate_rejected"] == "check_failed"
    assert set(hooks.RECORDED_AS.values()) == set(hooks.HookKind.__args__)
    assert not hooks.HOOK_OUTPUTS & set(hooks.RECORDED_AS)


def test_continuity_records_a_planted_regression_once_and_its_resolution(tmp_path: Path) -> None:
    store = StudioStore(tmp_path)
    run = _run_with_a_shield(store)
    paint = run.stage("D8")
    paint.state, paint.iteration = "approved", 1
    paint.requirement_results = [RequirementResult(requirement_id="req_color_shield_blue", stage_id="D8",
                                                   result="fail", iteration=1, detail="brown")]
    store.save(run)
    store.event(run, "automatic_gate_passed", {"stage_id": "D8"})
    store.event(run, "automatic_gate_passed", {"stage_id": "D8"})            # nothing new: no second record
    found = _events(store, run, "continuity_findings")
    assert len(found) == 1 and found[0]["payload"]["new"][0]["kind"] == "regression"
    assert found[0]["payload"]["new"][0]["owner"] == "D8" and found[0]["payload"]["after"] == "stage_completed"
    paint.requirement_results = [RequirementResult(requirement_id="req_color_shield_blue", stage_id="D8",
                                                   result="pass", iteration=2)]
    paint.iteration = 2
    store.save(run)
    store.event(run, "repair_verified", {"stage_id": "D8"})
    resolved = _events(store, run, "continuity_findings")[-1]["payload"]
    assert resolved["findings"] == [] and resolved["resolved"][0]["requirement_id"] == "req_color_shield_blue"


def test_the_budget_guard_records_exhaustion_once(tmp_path: Path) -> None:
    store = StudioStore(tmp_path)
    run = _run_with_a_shield(store)
    run.optimizer.max_attempts = 1
    from text2model_forge.studio_requirements import note_repair

    note_repair(run, target="req_color_shield_blue", stage_id="D8", operation="surface.recolor_part", iteration=1)
    store.save(run)
    store.event(run, "automatic_retry_scheduled", {"stage_id": "D8"})
    store.event(run, "stage_overrides_applied", {"stage_id": "D8"})
    assert len(_events(store, run, "repair_budget_exhausted")) == 1


def test_a_failing_hook_is_recorded_and_never_breaks_the_run(tmp_path: Path, monkeypatch) -> None:
    store = StudioStore(tmp_path)
    run = _run_with_a_shield(store)

    def broken(store_, run_, event):
        raise RuntimeError("boom")

    monkeypatch.setitem(hooks.HANDLERS, "intent_compiled", [broken])
    store.event(run, "intent_compiled", {"stage_id": "D0"})
    failed = _events(store, run, "hook_failed")
    assert failed and failed[0]["payload"]["hook"] == "broken" and failed[0]["payload"]["on"] == "intent_compiled"
    assert store.load(run.run_id).revision == run.revision                  # the run is saved and consistent
