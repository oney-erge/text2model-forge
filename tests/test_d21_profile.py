"""D2.1's window profile and contract (data-curation-plan 8.0a steps 3-11) on a small synthetic run."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import standing_height
from text2model_forge.learn.curation import configure
from text2model_forge.learn.curation import convert as pc
from text2model_forge.learn.curation import profile_d21 as P
from text2model_forge.learn.curation import rights as R
from text2model_forge.learn.synth.briefs import EXAMPLES
from text2model_forge.learn.synth.engine import synthesize
from text2model_forge.learn.synth.program import parse
from text2model_forge.learn.synth.rigs import make_rig

WALK = {"brief": "walk", "rig": "x", "duration_s": 8.0, "loop": True, "root": {"path": "line", "speed_h_s": 0.8},
        "gait": {"pattern": "walk", "cycle_s": 1.0, "duty": 0.6, "lift_h": 0.06}}
IDLE = {"brief": "idle", "rig": "x", "duration_s": 6.0, "layers": [{"joints": "spine_02", "amp_deg": 3, "period_s": 3.0}]}


def _save(run: Path, source: str, take_id: str, performer: str, family: str, program, caption: str, seed: int) -> None:
    spec = make_rig(family, seed=seed)
    clip, _ = synthesize(program, spec)
    prov = pc._provenance_json(source, category={"humanoid": "bipedal", "quadruped": "quadrupedal"}[family])
    pc._save_converted(run / "converted" / source / f"{take_id}.npz", spec, clip, source_id=source, take_id=take_id,
                       performer_id=performer, rig_id=f"{source}-{performer}", caption_original=caption, fps_source=30.0,
                       units_to_m=1.0, rest_height=float(standing_height(spec)),
                       ground_z_source=0.0, transform=np.eye(4), provenance=prov, flags={}, measurements={})


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("d21")
    configure(root)
    strike = parse(EXAMPLES["humanoid"][1])[0].model_copy(update={"duration_s": 4.5})
    trot = parse(EXAMPLES["quadruped"][0])[0].model_copy(update={"duration_s": 8.0})
    readings = []
    for n in range(8):
        performer = f"{n:02d}"
        for kind, program, caption, action in (("walk", parse(WALK)[0], "walk forward", "walk_forward"),
                                               ("idle", parse(IDLE)[0], "stand idle and wait", "idle"),
                                               ("strike", strike, "swing a sword down", "attack_strike")):
            take_id = f"cmu-{performer}-{kind}"
            _save(root, "cmu-mocap", take_id, performer, "humanoid", program, caption, seed=n)
            readings.append({"take_id": take_id, "action": action, "secondary": [], "style": "neutral",
                             "in_place": False, "confidence": 0.9})
    for n in range(3):
        take_id = f"quat-{n}-trot"
        _save(root, "quaternius-animated", take_id, f"fox{n}", "quadruped", trot, "fox: trot", seed=20 + n)
        readings.append({"take_id": take_id, "action": "trot", "style": "neutral", "confidence": 0.9})
    _save(root, "cmu-mocap", "cmu-99-unread", "99", "humanoid", parse(WALK)[0], "walk", seed=99)
    _save(root, "cmu-mocap", "cmu-98-other", "98", "humanoid", parse(IDLE)[0], "conducting an orchestra", seed=98)
    _save(root, "cmu-mocap", "cmu-97-jump", "97", "humanoid", parse(IDLE)[0], "stand still", seed=97)
    readings += [{"take_id": "cmu-98-other", "action": "other"},
                 {"take_id": "cmu-97-jump", "action": "jump", "style": "neutral"}]   # neither candidate nor measured
    (root / "caption_ai.jsonl").write_text("".join(json.dumps(r) + "\n" for r in readings), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def built(run: Path) -> tuple[Path, dict]:
    configure(run)
    return run, P.run(sorted((run / "converted").glob("*")), overwrite=True)


def test_reading_batches_cover_the_unread_takes(run: Path) -> None:
    configure(run)
    result = P.run(sorted((run / "converted").glob("*")), prepare=True)
    assert result["to_read"] == 1
    batch = [json.loads(line) for line in (run / "reading" / "batch_0000.jsonl").read_text(encoding="utf-8").splitlines()]
    assert batch[0]["take_id"] == "cmu-99-unread" and "walk_forward" in batch[0]["candidates"]
    assert "caption_ai.jsonl" in (run / "reading" / "INSTRUCTIONS.md").read_text(encoding="utf-8")


def test_the_profile_labels_windows_splits_and_verifies(built: tuple[Path, dict]) -> None:
    run, summary = built
    configure(run)
    rows = [json.loads(line) for line in (run / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    review = [json.loads(line) for line in (run / "review_queue.jsonl").read_text(encoding="utf-8").splitlines()]
    dropped = [json.loads(line) for line in (run / "dropped.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["take_id"] for r in review} >= {"cmu-99-unread", "cmu-97-jump"}
    assert any(d["take_id"] == "cmu-98-other" for d in dropped)
    assert {r["family"] for r in rows} == {"humanoid", "quadruped"}
    assert {r["action"] for r in rows} == {"walk_forward", "idle", "attack_strike", "trot"}
    walk = next(r for r in rows if r["action"] == "walk_forward")
    assert walk["subset"] in ("standard", "long") and walk["measurements"]["direction"] == "forward"
    assert walk["text"]["caption_canonical"].startswith("A person walks") and walk["measurements"]["cycle_period_frames"]
    idle = next(r for r in rows if r["action"] == "idle")
    assert idle["in_place"] and idle["flags"]["visual_required"] and idle["text"]["caption_canonical"] == "A person stands idle."
    assert next(r for r in rows if r["action"] == "trot")["rights"]["bucket"] == "commercial"
    # splits: groups never straddle, every action with 3+ groups has test rows, a quadruped rig is held out
    by_group: dict[str, set] = {}
    for row in rows:
        by_group.setdefault(row["group_id"], set()).add(row["split"])
    assert all(len(s) == 1 for s in by_group.values())
    assert {r["action"] for r in rows if r["split"] == "test"} == {"walk_forward", "idle", "attack_strike", "trot"}
    assert not any("action cap" in d["reason"] for d in dropped)     # 4 actions: too few for a 15% cap
    assert summary["reading"]["agrees"] >= 27 and summary["actions_without_test_rows"] == []
    result = P.verify()
    assert result["ok"], result["errors"][:5]


def test_the_contract_catches_broken_rows(built: tuple[Path, dict]) -> None:
    run, _ = built
    configure(run)
    manifest = run / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    original = manifest.read_text(encoding="utf-8")
    rows[0]["text"]["caption_canonical"] = "A person walks (1.2 h/s)."
    rows[1]["action"] = "fly_flap"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    try:
        errors = " ".join(P.verify()["errors"])
        assert "not words only" in errors and ("no (humanoid, fly_flap) cell" in errors)
    finally:
        manifest.write_text(original, encoding="utf-8")


def test_measurement_rules_follow_8_3() -> None:
    base = {"d_f_h": 0.0, "d_side_h": 0.0, "speed_h_s": 0.0, "in_place": False, "flight_phase": False,
            "wing_stroke_h": 0.0, "root_lift_h": 0.0, "end_speed_h_s": 0.0}
    assert P.rule_passes("walk_backward", {**base, "d_f_h": -0.3}) and not P.rule_passes("walk_backward", {**base, "d_f_h": -0.1})
    assert P.rule_passes("run", {**base, "speed_h_s": 2.0, "flight_phase": True})
    assert not P.rule_passes("run", {**base, "speed_h_s": 2.0})                      # no flight phase: not a run
    assert P.rule_passes("punch", {**base, "end_speed_h_s": 2.0}) and P.rule_passes("dance", base) is None


def test_uniml3d_rows_stay_research_until_the_rights_hand_check(tmp_path: Path) -> None:
    rights = {"a" * 32: {"bucket": "commercial", "licence": "by", "attribution": "x"},
              "b" * 32: {"bucket": "excluded", "reason": "mentions Mixamo"}}
    assert R.bucket_for("a" * 32, rights, None)[0] == "research"
    assert R.bucket_for("a" * 32, rights, {"checked": True, "matches": True})[0] == "commercial"
    assert R.bucket_for("a" * 32, rights, {"checked": True, "matches": False})[0] == "research"
    assert R.bucket_for("b" * 32, rights, {"checked": True, "matches": True})[0] == "excluded"
    assert R.bucket_for("c" * 24, rights, {"checked": True, "matches": True})[0] == "research"


def test_the_rights_step_resolves_objects_and_flags_mixamo(tmp_path: Path) -> None:
    import gzip

    configure(tmp_path)
    good, bad = "1" * 32, "2" * 32
    spec = make_rig("humanoid")
    clip, _ = synthesize(parse(IDLE)[0].model_copy(update={"duration_s": 1.0}), spec)
    for uid, caption in ((good, "An object waves."), (bad, "An object dances, from mixamo.")):
        pc._save_converted(tmp_path / "converted" / R.SOURCE_ID / f"{uid}-0.npz", spec, clip, source_id=R.SOURCE_ID,
                           take_id=f"{uid}-0", performer_id=uid, rig_id=uid, caption_original=caption, fps_source=30.0,
                           units_to_m=1.0, rest_height=1.7, ground_z_source=0.0, transform=np.eye(4), provenance="{}",
                           flags={}, measurements={})
    meta = {uid: {"license": "by", "name": "n", "user": {"username": "u"}, "viewerUrl": f"https://sketchfab.com/{uid}"}
            for uid in (good, bad)}
    files = {"object-paths.json.gz": {good: "glbs/000-001/x.glb", bad: "glbs/000-001/y.glb"}, "metadata/000-001.json.gz": meta}
    records = R.collect(tmp_path / "converted" / R.SOURCE_ID, cache=tmp_path / "cache",
                        fetch=lambda url: gzip.compress(json.dumps(files[url.split("/main/")[1]]).encode()))
    assert records[good]["bucket"] == "commercial" and records[bad]["bucket"] == "excluded"


def test_a_take_the_rights_step_excluded_never_reaches_the_manifest(tmp_path: Path) -> None:
    configure(tmp_path)
    kept, excluded = "1" * 32, "2" * 32
    for seed, uid in enumerate((kept, excluded)):
        _save(tmp_path, R.SOURCE_ID, f"{uid}-0", uid, "humanoid", parse(WALK)[0], "An object walks forward.", seed=5 + seed)
    (tmp_path / "rights_handcheck.json").write_text(json.dumps({"checked": True, "matches": True}), encoding="utf-8")
    readings = [{"take_id": f"{uid}-0", "action": "walk_forward", "style": "neutral"} for uid in (kept, excluded)]
    (tmp_path / "caption_ai.jsonl").write_text("".join(json.dumps(r) + "\n" for r in readings), encoding="utf-8")
    folders = sorted((tmp_path / "converted").glob("*"))
    P.run(folders, overwrite=True)                       # before the rights step ruled: both have windows
    before = {p.name for p in (tmp_path / "windows").glob("*/*.npz")}
    assert any(name.startswith(excluded) for name in before)
    (tmp_path / "rights.json").write_text(json.dumps({kept: {"bucket": "commercial", "licence": "by", "attribution": "a"},
                                                      excluded: {"bucket": "excluded", "reason": "rig names a banned source"}}),
                                          encoding="utf-8")
    P.run(folders, overwrite=True)
    rows = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and {r["take_id"] for r in rows} == {f"{kept}-0"}
    dropped = [json.loads(line) for line in (tmp_path / "dropped.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(d["take_id"] == f"{excluded}-0" and d["reason"].startswith("rights excluded") for d in dropped)
    after = {p.name for p in (tmp_path / "windows").glob("*/*.npz")}
    assert after == {f"{r['row_id']}.npz" for r in rows}  # the rebuild removed the excluded take's windows


def test_a_walk_that_curves_is_still_a_walk_forward() -> None:
    from text2model_forge.articulation.motion import clip_world, joint_positions

    spec = make_rig("humanoid", seed=4)
    arc = parse({**WALK, "root": {"path": "arc", "speed_h_s": 0.8, "turn_deg": 180}})[0]
    clip, _ = synthesize(arc, spec)
    m = P.measure(spec, joint_positions(clip_world(spec, clip)), standing_height(spec), clip.fps)
    assert m["net_d_f_h"] < 3.0 < m["d_f_h"] and P.rule_passes("walk_forward", m)
    assert m["direction"] == "forward" and abs(m["turn_deg"]) > 150


def test_no_action_is_more_than_the_cap_of_train() -> None:
    from types import SimpleNamespace

    rows = [SimpleNamespace(split="train", action="walk_forward", row_id=f"w{n}", take=SimpleNamespace(take_id="t"))
            for n in range(500)]
    rows += [SimpleNamespace(split="train", action=f"a{k}", row_id=f"a{k}-{n}", take=SimpleNamespace(take_id="t"))
             for k in range(7) for n in range(40)]
    rows += [SimpleNamespace(split="test", action="walk_forward", row_id="x", take=SimpleNamespace(take_id="t"))]
    kept, cut = P.cap_actions(rows)
    train = Counter(r.action for r in kept if r.split == "train")
    assert train["walk_forward"] <= P.ACTION_CAP * sum(train.values()) + 1 and len(cut) == 500 - train["walk_forward"]
    assert any(r.split == "test" for r in kept) and all(train[f"a{k}"] == 40 for k in range(7))


def test_windows_turn_the_motion_not_the_rig() -> None:
    from text2model_forge.articulation.motion import clip_world, joint_positions
    from text2model_forge.learn.curation import convert as pc

    spec = make_rig("quadruped", seed=3)
    clip, _ = synthesize(parse(EXAMPLES["quadruped"][0])[0], spec)
    yaw = pc._yaw_to_forward(np.array([1.0, 0.4]))
    turned = P._turn_root(spec, clip, yaw)
    before, after = joint_positions(clip_world(spec, clip)), joint_positions(clip_world(spec, turned))
    assert np.allclose(after, before @ yaw.T, atol=1e-6)


# --- measured sources and child performers (reviewer, 6 December; data-curation-plan 8.0a item 8)
TURN = {"brief": "turn", "rig": "x", "duration_s": 5.0, "root": {"path": "circle", "speed_h_s": 0.0, "turn_deg": 180.0},
        "layers": [{"joints": "spine_02", "amp_deg": 1, "period_s": 3.0}]}


def test_a_window_is_labelled_by_measurement_and_a_take_can_hold_several_actions(tmp_path: Path) -> None:
    configure(tmp_path)
    spec = make_rig("humanoid", seed=3)
    h = standing_height(spec)

    def measure_of(program: dict):
        clip, _ = synthesize(parse(program)[0], spec)
        from text2model_forge.articulation.motion import clip_world, joint_positions

        positions = joint_positions(clip_world(spec, clip))
        m = P.measure(spec, positions, h, clip.fps)
        return P.measured_action(spec, positions, h, clip.fps, m), m

    assert measure_of({**WALK, "duration_s": 4.0})[0] == "walk_forward"
    assert measure_of({**IDLE, "duration_s": 4.0})[0] == "idle"
    run_action, _ = measure_of({"brief": "run", "rig": "x", "duration_s": 4.0, "loop": True, "root": {"path": "line", "speed_h_s": 2.6},
                                "gait": {"pattern": "run", "cycle_s": 0.6, "duty": 0.35, "lift_h": 0.12}})
    assert run_action in ("run", "walk_forward", None)           # a flight phase decides; never idle or turn
    assert measure_of({"brief": "stand", "rig": "x", "duration_s": 4.0, "root": {"path": "line", "speed_h_s": 0.8},
                       "gait": {"pattern": "walk", "cycle_s": 1.0, "duty": 0.6, "lift_h": 0.0}})[0] != "idle"


def _save_clip(run: Path, source: str, take_id: str, performer: str, spec, clip, caption: str) -> None:
    prov = pc._provenance_json(source, category="bipedal")
    pc._save_converted(run / "converted" / source / f"{take_id}.npz", spec, clip, source_id=source, take_id=take_id,
                       performer_id=performer, rig_id=f"{source}-{performer}", caption_original=caption, fps_source=30.0,
                       units_to_m=1.0, rest_height=float(standing_height(spec)),
                       ground_z_source=0.0, transform=np.eye(4), provenance=prov, flags={}, measurements={})


def _walk_then_stand(spec, walk_s: float = 4.0, stand_s: float = 6.0):
    """One take of 10 s: 4 s of walking, then 6 s standing where the walk ended (a whole 4 s window of each)."""
    from text2model_forge.articulation.motion import MotionClip

    walk, _ = synthesize(parse({**WALK, "duration_s": walk_s})[0], spec)
    stand, _ = synthesize(parse({**IDLE, "duration_s": stand_s})[0], spec)
    root = np.concatenate([walk.root_translation, stand.root_translation + (walk.root_translation[-1] - stand.root_translation[0])
                           * np.array([1.0, 1.0, 0.0])])
    return MotionClip(fps=walk.fps, joint_ids=walk.joint_ids, rotations=np.concatenate([walk.rotations, stand.rotations]),
                      root_translation=root, name="walk then stand")


def _step(tmp_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Run the window step; its manifest rows, dropped windows and review queue."""
    P.run(sorted((tmp_path / "converted").glob("*")), overwrite=True)

    def read(name: str) -> list[dict]:
        path = tmp_path / name
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return read("manifest.jsonl"), read("dropped.jsonl"), read("review_queue.jsonl")


# Reviewer ruling of 6 December, night (data-curation-plan 8.0a item 9, "Reviewer ruling: measured labels").


def test_a_reaction_source_gives_no_measured_walks_but_motion_matching_does(tmp_path: Path) -> None:
    configure(tmp_path)
    walk = parse(WALK)[0]
    _save(tmp_path, "sam", "sam-walk", "p1", "humanoid", walk, "reacts to a sound", seed=3)
    _save(tmp_path, "motion-matching-env", "emm-walk", "p2", "humanoid", walk, "a1 1", seed=4)
    rows, dropped, queue = _step(tmp_path)
    assert any(r["take_id"] == "emm-walk" and r["action"] == "walk_forward" for r in rows)
    assert not any(r["take_id"] == "sam-walk" and r["action"] in ("walk_forward", "run") for r in rows)
    assert any(d["take_id"] == "sam-walk" and "not used for a reaction source" in d["reason"] for d in dropped)
    assert queue == []                       # a failed measured window is dropped, not held for review


def test_a_measured_walk_has_to_walk_for_at_least_half_its_window(tmp_path: Path) -> None:
    configure(tmp_path)
    spec = make_rig("humanoid", seed=3)
    # 1.5 s of walking and 2.5 s standing: one 4 s window that reads as a walk by distance, but walks in a third of it.
    _save_clip(tmp_path, "motion-matching-env", "step-and-stop", "p1", spec, _walk_then_stand(spec, 1.5, 2.5), "a3 1")
    _save_clip(tmp_path, "motion-matching-env", "long-walk", "p2", spec, _walk_then_stand(spec, 3.0, 1.0), "a4 1")
    rows, dropped, _ = _step(tmp_path)
    assert not any(r["take_id"] == "step-and-stop" and r["action"] == "walk_forward" for r in rows)
    assert any(d["take_id"] == "step-and-stop" and "measured walk is not sustained" in d["reason"] for d in dropped)
    assert any(r["take_id"] == "long-walk" and r["action"] == "walk_forward" for r in rows)
    spec_w, walk_positions, height = _walk_positions(120)
    from text2model_forge.articulation.motion import clip_world, joint_positions

    stand_clip, _ = synthesize(parse({**IDLE, "duration_s": 4.0})[0], spec_w)
    assert P.walking_share(spec_w, walk_positions, height, 30.0) > 0.9
    assert P.walking_share(spec_w, joint_positions(clip_world(spec_w, stand_clip)), height, 30.0) == 0.0


def test_a_measured_idle_allows_the_upper_body_to_move_at_most_a_tenth_of_a_body_height(tmp_path: Path) -> None:
    configure(tmp_path)
    spec = make_rig("humanoid", seed=3)
    from text2model_forge.articulation.motion import clip_world, joint_positions

    def excursion(amp: float) -> float:
        clip, _ = synthesize(parse({**IDLE, "duration_s": 4.0, "layers": [
            {"joints": "upper_arm_l", "axis": "pitch", "amp_deg": amp, "period_s": 2}]})[0], spec)
        return P.upper_body_excursion_h(spec, joint_positions(clip_world(spec, clip)), standing_height(spec))

    # Arm swings the old 0.20 h limit let through, and a plain stand with a breathing layer.
    amp = next(a for a in range(6, 60, 2) if excursion(a) > 0.12)
    assert 0.10 < excursion(amp) < 0.20
    _save(tmp_path, "sam", "gesturing", "p1", "humanoid",
          parse({**IDLE, "layers": [{"joints": "upper_arm_l", "axis": "pitch", "amp_deg": amp, "period_s": 2}]})[0],
          "reacts to a sound", seed=3)
    _save(tmp_path, "sam", "standing", "p2", "humanoid", parse(IDLE)[0], "reacts to a sound", seed=3)
    rows, dropped, queue = _step(tmp_path)
    assert any(r["take_id"] == "standing" and r["action"] == "idle" for r in rows)
    assert not any(r["take_id"] == "gesturing" for r in rows)
    assert any(d["take_id"] == "gesturing" and "upper-body movement" in d["reason"] for d in dropped)
    assert queue == []


def test_a_measured_turn_that_happens_in_the_last_quarter_is_a_startle_not_a_turn(tmp_path: Path) -> None:
    from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions

    configure(tmp_path)
    spec = make_rig("humanoid", seed=3)
    still, _ = synthesize(parse({**IDLE, "duration_s": 3.0})[0], spec)
    spin, _ = synthesize(parse({**TURN, "duration_s": 1.0})[0], spec)
    late = MotionClip(fps=still.fps, joint_ids=still.joint_ids, rotations=np.concatenate([still.rotations, spin.rotations]),
                      root_translation=np.concatenate([still.root_translation, spin.root_translation
                                                       + (still.root_translation[-1] - spin.root_translation[0])]),
                      name="still then spin")
    assert len(late.rotations) == 120                                  # one whole 4 s window
    _save_clip(tmp_path, "sam", "startle", "p1", spec, late, "reacts to a sound")
    _save(tmp_path, "sam", "turn-round", "p2", "humanoid", parse(TURN)[0], "reacts to a sound", seed=3)
    # The spread-out turn is kept and the late one is dropped, whatever else the measurements say of them.
    positions = joint_positions(clip_world(spec, late))
    assert P.turn_last_quarter_share(spec, positions) > 0.9
    rows, dropped, _ = _step(tmp_path)
    assert any(r["take_id"] == "turn-round" and r["action"] == "turn" for r in rows)
    assert not any(r["take_id"] == "startle" for r in rows)
    assert any(d["take_id"] == "startle" and "last quarter" in d["reason"] for d in dropped)


def test_measured_sources_skip_reading_and_get_per_window_actions_and_child_captions(tmp_path: Path) -> None:
    configure(tmp_path)
    for n in range(4):          # a source with no text, ids only: each take walks, then stands
        spec = make_rig("humanoid", seed=n)
        _save_clip(tmp_path, "motion-matching-env", f"emm-{n}", f"p{n}", spec, _walk_then_stand(spec), f"a{n} 1")
    walk = parse(WALK)[0]
    _save(tmp_path, "adult2child", "kid-1", "adult2child-child013", "humanoid", walk, "pose child 013 walk", seed=13)
    _save(tmp_path, "adult2child", "adult-1", "adult2child-adult001", "humanoid", walk, "pose adult 001 walk", seed=14)
    readings = [{"take_id": "kid-1", "action": "walk_forward", "style": "neutral"},
                {"take_id": "adult-1", "action": "walk_forward", "style": "neutral"}]
    (tmp_path / "caption_ai.jsonl").write_text("".join(json.dumps(r) + "\n" for r in readings), encoding="utf-8")
    # Reading batches never hold the measured source's takes.
    assert P.run(sorted((tmp_path / "converted").glob("*")), prepare=True)["to_read"] == 0
    summary = P.run(sorted((tmp_path / "converted").glob("*")), overwrite=True)
    rows = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    emm = [r for r in rows if r["source_id"] == "motion-matching-env"]
    assert {"walk_forward", "idle"} <= {r["action"] for r in emm}                  # one take, two actions
    assert all(r["text"]["caption_ai"]["label_source"] == "measured" for r in emm)
    assert all(r["flags"]["visual_required"] == (r["action"] != "walk_forward") for r in emm)      # no 8.3 rule: look
    assert summary["reading"]["measured_source"] == 4
    kid = next(r for r in rows if r["take_id"] == "kid-1")["text"]["caption_canonical"]
    grown = next(r for r in rows if r["take_id"] == "adult-1")["text"]["caption_canonical"]
    assert kid.startswith("A child ") and grown.startswith("A person ")


def test_a_window_that_matches_no_measured_rule_is_dropped_with_its_reason(tmp_path: Path) -> None:
    configure(tmp_path)
    creep = {"brief": "x", "rig": "x", "duration_s": 8.0, "root": {"path": "line", "speed_h_s": 0.04},
             "gait": {"pattern": "walk", "cycle_s": 1.0, "duty": 0.6, "lift_h": 0.06}}   # feet step, the body barely moves
    _save(tmp_path, "motion-matching-env", "emm-creep", "p0", "humanoid", parse(creep)[0], "a9 9", seed=5)
    P.run(sorted((tmp_path / "converted").glob("*")), overwrite=True)
    dropped = [json.loads(line) for line in (tmp_path / "dropped.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("matches no measured rule" in item["reason"] for item in dropped)


# --------------------------------------------------------------------------- D2.1's gate and window defects (8.0a item 9)


def _walk_positions(frames: int = 60) -> tuple["object", np.ndarray, float]:
    """A humanoid walk's world joint positions (frames, J, 3), and its standing height."""
    from text2model_forge.articulation.motion import clip_world, joint_positions

    spec = make_rig("humanoid", seed=3)
    clip, _ = synthesize(parse(WALK)[0], spec)
    return spec, joint_positions(clip_world(spec, clip))[:frames].copy(), float(standing_height(spec))


def test_window_defects_each_drop_a_window_with_their_own_reason() -> None:
    spec, walk, h = _walk_positions()
    assert P.window_defect(spec, walk, h, 30.0, "walk_forward") is None             # a real walk passes
    frozen = np.repeat(walk[:1], 60, axis=0)
    assert "frozen" in P.window_defect(spec, frozen, h, 30.0, "idle")
    assert "floating" in P.window_defect(spec, walk + np.array([0, 0, 0.3 * h]), h, 30.0, "walk_forward")
    assert "sunk" in P.window_defect(spec, walk - np.array([0, 0, 0.2 * h]), h, 30.0, "walk_forward")
    glitch = walk.copy()
    glitch[30, 0] += np.array([0.0, 0.0, 1.0 * h])                                    # one joint jumps a height in one frame
    reason = P.window_defect(spec, glitch, h, 30.0, "attack_strike")
    assert "spike" in reason and "h/s" in reason
    # Just under each threshold is kept: the stillest real idle moves 0.019 h, a fast clean motion 10.9 h/s.
    slight = np.repeat(walk[:1], 60, axis=0)
    slight[::2, 0, 0] += 0.019 * h
    assert P.window_defect(spec, slight, h, 30.0, "idle") is None
    quick = walk.copy()
    quick[30, 0] += np.array([0.0, 0.0, 0.3 * h])                                     # 9 h/s at 30 fps
    assert P.window_defect(spec, quick, h, 30.0, "attack_strike") is None


def test_an_inverted_window_is_kept_for_a_fall_and_dropped_for_a_walk() -> None:
    spec, walk, h = _walk_positions()
    upside_down = walk.copy()
    upside_down[..., 2] = walk[..., 2].max() - walk[..., 2]                           # the same motion, head below the hips
    assert "inverted" in P.window_defect(spec, upside_down, h, 30.0, "walk_forward")
    assert "inverted" in P.window_defect(spec, upside_down, h, 30.0, "idle")
    for action in ("fall", "kick", "dance", "get_up", "crouch"):                      # the motion itself, so it stays
        assert P.window_defect(spec, upside_down, h, 30.0, action) is None, action


def test_defective_windows_are_dropped_with_their_reasons_by_the_step(tmp_path: Path) -> None:
    configure(tmp_path)
    _save(tmp_path, "cmu-mocap", "cmu-01-walk", "01", "humanoid", parse(WALK)[0], "walk forward", seed=1)
    frozen = {"brief": "x", "rig": "x", "duration_s": 8.0}                           # no motion at all
    _save(tmp_path, "cmu-mocap", "cmu-02-dead", "02", "humanoid", parse(frozen)[0], "walk forward", seed=2)
    readings = [{"take_id": "cmu-01-walk", "action": "walk_forward", "style": "neutral"},
                {"take_id": "cmu-02-dead", "action": "walk_forward", "style": "neutral"}]
    (tmp_path / "caption_ai.jsonl").write_text("".join(json.dumps(r) + "\n" for r in readings), encoding="utf-8")
    P.run(sorted((tmp_path / "converted").glob("*")), overwrite=True)
    dropped = [json.loads(line) for line in (tmp_path / "dropped.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(d["take_id"] == "cmu-02-dead" and "frozen" in d["reason"] for d in dropped)
    rows = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["take_id"] for r in rows} == {"cmu-01-walk"}


def _grounded_humanoid(hip_scale: float):
    """The synthetic humanoid with its hips ``hip_scale`` times as far apart, standing on z = 0."""
    from text2model_forge.articulation.motion import joint_positions, rest_world

    spec = make_rig("humanoid", seed=1)
    joints = [j.model_copy(update={"translation": (j.translation[0] * hip_scale, *j.translation[1:])})
              if j.semantic in ("thigh_l", "thigh_r") else j for j in spec.joints]
    spec = spec.model_copy(update={"joints": joints})
    low = float(joint_positions(rest_world(spec))[:, 2].min())
    joints = [j.model_copy(update={"translation": (*j.translation[:2], j.translation[2] - low)}) if j.parent_id is None else j
              for j in spec.joints]
    return spec.model_copy(update={"joints": joints})


def _gate_take(run: Path, name: str, spec, clip=None):
    from text2model_forge.learn.curation import gate

    clip = clip or synthesize(parse(WALK)[0], spec)[0]
    path = run / f"{name}.npz"
    pc._save_converted(path, spec, clip, source_id="cmu-mocap", take_id=name, performer_id="01", rig_id="cmu-01",
                       caption_original="walk", fps_source=30.0, units_to_m=1.0, rest_height=float(standing_height(spec)),
                       ground_z_source=0.0, transform=np.eye(4), provenance=pc._provenance_json("cmu-mocap", category="bipedal"),
                       flags={}, measurements={})
    return gate._load_take(path)


def test_the_d21_gate_passes_cmus_wide_hip_skeleton_and_still_refuses_a_thigh_mapped_to_the_knee(tmp_path: Path) -> None:
    from text2model_forge.articulation.motion import joint_positions, rest_world
    from text2model_forge.learn.curation import gate

    configure(tmp_path)
    for scale, name, d21_failures in ((1.95, "wide", []), (3.1, "knee", ["femur_pivot_not_hip_l", "femur_pivot_not_hip_r"])):
        spec = _grounded_humanoid(scale)
        rest = joint_positions(rest_world(spec))
        sem = {j.semantic: i for i, j in enumerate(spec.joints)}
        separation = float(np.linalg.norm(rest[sem["thigh_l"]] - rest[sem["thigh_r"]]) / standing_height(spec))
        take = _gate_take(tmp_path, name, spec)
        row = gate.evaluate(take, "d2.1")
        assert row["failures"] == d21_failures, (name, separation)
        assert row["reader_failures"] == d21_failures and row["content_failures"] == []   # take-level: they count toward 4.5's stop rules
        if name == "wide":                                  # CMU 106 and 141: 0.257 h apart; D1.1's 0.10 h refuses it
            assert 0.25 < separation < 0.27
            assert gate.evaluate(take, "d1.1")["failures"] == ["femur_pivot_not_hip_l", "femur_pivot_not_hip_r"]


def test_the_d21_gate_reports_a_cartwheels_motion_but_does_not_refuse_it(tmp_path: Path) -> None:
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.learn.curation import gate

    configure(tmp_path)
    spec = _grounded_humanoid(1.0)
    clip, _ = synthesize(parse(WALK)[0], spec)
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    rotations = clip.rotations.copy()
    rotations[:, root] = (1.0, 0.0, 0.0, 0.0)               # upside down for the whole take (180 degrees about X)
    upside_down = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations,
                             root_translation=clip.root_translation + np.array([0.0, 0.0, 2.0]), name="flip")
    take = _gate_take(tmp_path, "flip", spec, upside_down)
    assert "body_inverted" in gate.evaluate(take, "d1.1")["failures"]
    row = gate.evaluate(take, "d2.1")
    assert row["ok"] and row["failures"] == [] and row["content_failures"] == []
    assert row["head_below_hips_fraction"] > 0.9            # still measured, for information


def test_a_source_is_stopped_by_a_reader_failure_in_its_sample_or_a_high_rate() -> None:
    from text2model_forge.learn.curation import gate

    limits = gate.THRESHOLDS_D21
    counts = {"evaluated": 100, "reader_failed": 0, "content_failed": 0, "sample_evaluated": 20, "sample_reader_failed": 0}
    allowed, stopped = gate.source_policy({"fine": counts,
                                           "sampled": {**counts, "reader_failed": 1, "sample_reader_failed": 1},
                                           "rate": {**counts, "reader_failed": 6},
                                           "content": {**counts, "content_failed": 26}}, limits)
    assert allowed == ["fine"]
    assert {e["source_id"]: e["reason"] for e in stopped} == {"sampled": "reader_failure_in_sample", "rate": "reader_failure_rate",
                                                              "content": "content_failure_rate"}


def test_the_step_refuses_a_d11_gate_and_drops_a_source_the_d21_gate_stopped(tmp_path: Path) -> None:
    configure(tmp_path)
    for n in range(2):
        _save(tmp_path, "cmu-mocap", f"cmu-0{n}-walk", f"0{n}", "humanoid", parse(WALK)[0], "walk forward", seed=n)
    folders = sorted((tmp_path / "converted").glob("*"))
    (tmp_path / "gate.json").write_text(json.dumps({"gate_version": "d1.1-v2"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="gate --profile d2.1"):
        P.run(folders, prepare=True)
    (tmp_path / "gate.json").write_text(json.dumps({"gate_version": "d2.1-v1"}), encoding="utf-8")
    assert P.run(folders, prepare=True)["takes"] == 2
    (tmp_path / "gate_policy.json").write_text(json.dumps({"stopped_sources": [{"source_id": "cmu-mocap", "reason": "reader_failure_rate"}]}),
                                               encoding="utf-8")
    assert P.run(folders, prepare=True)["takes"] == 0


def test_human_mocap_is_humanoid_by_source_and_a_disagreeing_skeleton_waits_for_review(tmp_path: Path) -> None:
    configure(tmp_path)
    walk = parse(WALK)[0]
    trot = parse(EXAMPLES["quadruped"][0])[0].model_copy(update={"duration_s": 8.0})
    _save(tmp_path, "cmu-mocap", "cmu-01-walk", "01", "humanoid", walk, "walk forward", seed=1)
    _save(tmp_path, "cmu-mocap", "cmu-02-fox", "02", "quadruped", trot, "a trot", seed=2)           # a human source, a four-legged skeleton
    _save(tmp_path, "quaternius-animated", "quat-fox", "fox", "quadruped", trot, "fox: trot", seed=3)  # not a human source: kept
    folders = sorted((tmp_path / "converted").glob("*"))
    assert P.run(folders, prepare=True)["takes"] == 2
    (tmp_path / "caption_ai.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in ({"take_id": "cmu-01-walk", "action": "walk_forward", "style": "neutral"},
                                               {"take_id": "quat-fox", "action": "trot", "style": "neutral"})), encoding="utf-8")
    P.run(folders, overwrite=True)
    queue = [json.loads(line) for line in (tmp_path / "review_queue.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(q["take_id"] == "cmu-02-fox" and "held for review, not relabelled" in q["reason"] for q in queue)


# --------------------------------------------------------------------------- 100STYLE's styles in captions (8.0a item 9)


def test_a_100style_take_is_captioned_with_its_own_style(tmp_path: Path) -> None:
    from text2model_forge.learn.curation import taxonomy as T

    configure(tmp_path)
    _save(tmp_path, "100style", "100style-Akimbo_FW", "100style", "humanoid", parse(WALK)[0],
          "akimbo style: Hands on hips. walking forwards.", seed=3)
    _save(tmp_path, "100style", "100style-LeftHop_FW", "100style", "humanoid", parse(WALK)[0],
          "left hop style: Hop on left foot. walking forwards.", seed=4)
    readings = [{"take_id": t, "action": "walk_forward", "style": "neutral"} for t in ("100style-Akimbo_FW", "100style-LeftHop_FW")]
    (tmp_path / "caption_ai.jsonl").write_text("".join(json.dumps(r) + "\n" for r in readings), encoding="utf-8")
    P.run(sorted((tmp_path / "converted").glob("*")), overwrite=True)
    rows = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    captions = {r["take_id"]: r["text"]["caption_canonical"] for r in rows}
    assert "with hands on hips." in captions["100style-Akimbo_FW"] and captions["100style-Akimbo_FW"].startswith("A person walks")
    assert ", hopping on the left foot." in captions["100style-LeftHop_FW"]
    assert len(T.STYLE_PHRASES_100STYLE) == 100 and T.STYLE_PHRASES_100STYLE["neutral"] == ""
    assert T.style_phrase_100style("neutral style: Normal walking. walking forwards.") == ""


# --------------------------------------------------------------------------- calibration T-poses (6A ruling, 7 December)


def _arms_out(spec, clip, frames: int, at: int):
    """``frames`` frames of the rig standing with both upper arms raised to horizontal, at the root of frame ``at``."""
    from text2model_forge.articulation.motion import MotionClip, rest_world

    rest = rest_world(spec)[:, :3, 3]
    sem = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
    rotations = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (frames, len(clip.joint_ids), 1))
    order = {j: n for n, j in enumerate(clip.joint_ids)}
    for side, sign in (("l", 1.0), ("r", -1.0)):
        upper = spec.joints[sem[f"lower_arm_{side}"]].parent_id
        shoulder, hand = rest[[n for n, j in enumerate(spec.joints) if j.joint_id == upper][0]], rest[sem[f"hand_{side}"]]
        angle = np.arctan2(shoulder[2] - hand[2], abs(hand[0] - shoulder[0]))          # down from horizontal
        half = -sign * angle / 2                                                        # raise it about the forward axis
        rotations[:, order[upper]] = [0.0, np.sin(half), 0.0, np.cos(half)]
    root = np.tile(clip.root_translation[at], (frames, 1))
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=root)


def test_a_take_that_opens_and_ends_in_a_calibration_t_pose_is_windowed_between_them(tmp_path: Path) -> None:
    from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions

    configure(tmp_path)
    spec = make_rig("humanoid", seed=1)
    walk, _ = synthesize(parse(WALK)[0].model_copy(update={"duration_s": 9.0}), spec)
    lead, tail = _arms_out(spec, walk, 40, 0), _arms_out(spec, walk, 30, walk.frames - 1)
    clip = MotionClip(fps=walk.fps, joint_ids=list(walk.joint_ids),
                      rotations=np.concatenate([lead.rotations, walk.rotations, tail.rotations]),
                      root_translation=np.concatenate([lead.root_translation, walk.root_translation, tail.root_translation]))
    h = float(standing_height(spec))
    mask = P.tpose_frames(spec, joint_positions(clip_world(spec, clip)), h)
    assert mask[:40].all() and not mask[40:-30].any() and mask[-30:].all()           # the detector sees only the T-poses
    first, last = P.calibration_span(spec, joint_positions(clip_world(spec, clip)), h)
    assert (first, last) == (40 + P.CALIBRATION_MARGIN_FRAMES, clip.frames - 30 - P.CALIBRATION_MARGIN_FRAMES)
    assert P.calibration_span(spec, joint_positions(clip_world(spec, walk)), h) == (0, walk.frames)
    pc._save_converted(tmp_path / "converted" / "adult2child" / "a2c-t.npz", spec, clip, source_id="adult2child",
                       take_id="a2c-t", performer_id="adult01", rig_id="adult2child-adult01", caption_original="walk",
                       fps_source=30.0, units_to_m=1.0, rest_height=h, ground_z_source=0.0, transform=np.eye(4),
                       provenance=pc._provenance_json("adult2child", category="bipedal"), flags={}, measurements={})
    (tmp_path / "caption_ai.jsonl").write_text(json.dumps({"take_id": "a2c-t", "action": "walk_forward", "style": "neutral"}) + "\n",
                                               encoding="utf-8")
    P.run(sorted((tmp_path / "converted").glob("*")), overwrite=True)
    rows = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and min(r["window"]["start_frame"] for r in rows) == first
    assert max(r["window"]["end_frame"] for r in rows) <= last


def test_a_walk_whose_caption_names_terrain_or_another_gait_is_not_a_plain_walk(tmp_path: Path) -> None:
    configure(tmp_path)
    takes = {"cmu-01-plain": ("cmu-mocap", "walk forward"), "cmu-02-terrain": ("cmu-mocap", "walk on uneven terrain"),
             "a2c-03-skip": ("adult2child", "pose child 002 skip"), "100style-Skip_FW": ("100style", "skip style: Skipping. walking forwards.")}
    for n, (take_id, (source, caption)) in enumerate(takes.items()):
        _save(tmp_path, source, take_id, f"0{n}", "humanoid", parse(WALK)[0], caption, seed=10 + n)
    (tmp_path / "caption_ai.jsonl").write_text(
        "".join(json.dumps({"take_id": t, "action": "walk_forward", "style": "neutral"}) + "\n" for t in takes), encoding="utf-8")
    P.run(sorted((tmp_path / "converted").glob("*")), overwrite=True)
    kept = {json.loads(line)["take_id"] for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()}
    assert kept == {"cmu-01-plain", "100style-Skip_FW"}                 # 100STYLE's phrase carries its gait
    dropped = [json.loads(line) for line in (tmp_path / "dropped.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {d["take_id"] for d in dropped if d["reason"].startswith("caption names")} == {"cmu-02-terrain", "a2c-03-skip"}


def test_a_measured_reading_labels_each_window_and_a_phrase_and_held_item_reach_the_row(tmp_path: Path) -> None:
    """RoboMoCap (11 December): a take that changes action is read ``measured`` and each window gets its measured
    action; a carrying walk's reading says so in a phrase and names the box, so its caption is not a plain walk's and
    a gait word in the task text ("march") no longer drops it."""
    configure(tmp_path)
    for n in range(4):
        spec = make_rig("humanoid", seed=n)
        _save_clip(tmp_path, "robomocap", f"rm-{n}", f"p{n}", spec, _walk_then_stand(spec), "Walk; stop; stand.")
    _save(tmp_path, "robomocap", "rm-box", "p9", "humanoid", parse(WALK)[0], "March across the room with the box.", seed=9)
    readings = [{"take_id": f"rm-{n}", "action": "measured", "style": "neutral"} for n in range(4)]
    readings.append({"take_id": "rm-box", "action": "walk_forward", "style": "neutral",
                     "phrase": "carrying a box in both hands", "props": [{"category": "box", "hand": "both",
                                                                           "grip": "two_hand"}]})
    (tmp_path / "caption_ai.jsonl").write_text("".join(json.dumps(r) + "\n" for r in readings), encoding="utf-8")
    summary = P.run(sorted((tmp_path / "converted").glob("*")), overwrite=True)
    rows = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    measured = [r for r in rows if r["take_id"].startswith("rm-") and r["take_id"] != "rm-box"]
    assert {"walk_forward", "idle"} <= {r["action"] for r in measured}
    assert all(r["text"]["caption_ai"]["label_source"] == "measured" for r in measured)
    assert summary["reading"]["measured_reading"] == 4
    box = [r for r in rows if r["take_id"] == "rm-box"]
    assert box and all(r["text"]["caption_canonical"].endswith(", carrying a box in both hands.") for r in box)
    assert all(r["props"] == [{"category": "box", "hand": "both", "grip": "two_hand"}] for r in box)
    with pytest.raises(ValueError, match="lower-case words only"):
        P.reading_phrase({"phrase": "Carrying 2 boxes"})
