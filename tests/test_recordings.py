"""Recordings a bundle brings along for the details its model does not show (24 December)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import check as C  # noqa: E402
from forge_motion import direct as D  # noqa: E402
from forge_motion import exam_rules  # noqa: E402
from forge_motion import recordings as R  # noqa: E402
from forge_motion import recordings_build as B  # noqa: E402
from forge_motion import said  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, joint_positions  # noqa: E402
from text2model_forge.learn.motion_features import clip_features  # noqa: E402
from text2model_forge.learn.synth.rigs import body_scale, make_rig  # noqa: E402

CLAP, NOD, TALK = "A person claps.", "A person nods.", "A person gestures while talking."


def _raises_an_arm(spec, side: str, deg: float = -120.0, frames: int = 90) -> MotionClip:
    clip = MotionClip.rest(spec, frames)
    clip.fps = 30.0
    joint = next(n for n, j in enumerate(spec.joints) if j.semantic == f"upper_arm_{side}")
    share = np.sin(np.linspace(0, np.pi, frames))
    world_axis = np.array([1.0, 0.0, 0.0])
    from text2model_forge.articulation.motion import rest_world
    own_axis = rest_world(spec)[joint, :3, :3].T @ world_axis
    clip.rotations[:, joint] = axis_angle_to_quat(np.tile(own_axis, (frames, 1)), np.radians(deg) * share)
    return clip


def _entry(spec, clip, sentence=CLAP, action="gesture", ruled=False, credit="Somebody, CC0"):
    return {"action": action, "sentence": sentence, "ruled": ruled, "spec": spec, "clip": clip, "credit": credit, "licence": "CC0 1.0", "url": "https://example.org", "row": "r"}


def _hand(spec, clip, side):
    at = next(n for n, j in enumerate(spec.joints) if j.semantic == f"hand_{side}")
    return joint_positions(clip_world(spec, clip))[:, at, 2] / body_scale(spec)


def test_a_recording_comes_back_as_it_was_and_moves_another_body_the_same_way(tmp_path):
    source, other = make_rig("humanoid", seed=3), make_rig("humanoid", seed=8)
    left, right = _raises_an_arm(source, "l"), _raises_an_arm(source, "r")
    said_ = R.pack([_entry(source, left, credit="First"), _entry(source, right, credit="Second")], tmp_path / R.FILE)
    assert said_ == {"sentences": 1, "clips": 2, "skeletons": 1}
    kept = R.Recordings.beside(tmp_path)
    spec, clip = kept.clip(kept._by["gesture", CLAP][1])
    assert np.abs(clip_world(spec, clip) - clip_world(source, right)).max() < 2e-3 and clip.fps == 30.0
    assert kept.sentences() == {"gesture": {CLAP: 0.0}} and R.Recordings.beside(tmp_path / "none") is None

    (first, how), (second, _) = kept.on(other, "gesture", CLAP)
    rise = lambda clip, side: float(np.ptp(_hand(other, clip, side)))      # noqa: E731
    assert rise(first, "l") > 0.3 > 0.05 > rise(first, "r") and rise(second, "r") > 0.3 > 0.05 > rise(second, "l")
    assert (how["source"], how["credit"], how["way_shown"]) == ("recording", "First", True)
    assert next(kept.on(other, "gesture", CLAP, seed=2))[1]["credit"] == "Second"       # another seed, another recording first
    assert not list(kept.on(other, "gesture", NOD))


def test_a_recording_that_does_not_come_out_whole_is_passed_over(tmp_path, monkeypatch):
    source, other = make_rig("humanoid", seed=3), make_rig("humanoid", seed=8)
    R.pack([_entry(source, _raises_an_arm(source, side), credit=side, action="wave", ruled=True) for side in "lr"], tmp_path / R.FILE)
    kept = R.Recordings.beside(tmp_path)
    who = lambda: [how["credit"] for _, how in kept.on(other, "wave", CLAP)]      # noqa: E731
    monkeypatch.setattr(exam_rules, "score", lambda spec, family, action, clip: {"pass": True, "rule": "x"})
    assert who() == ["l", "r"]
    broken = lambda clip: np.ptp(_hand(other, clip, "l")) > 0.2      # noqa: E731
    monkeypatch.setattr(C, "check", lambda spec, clip, action=None: {"faults": [{"fault": "jumps"}] * int(broken(clip))})
    assert who() == ["r"]
    monkeypatch.setattr(exam_rules, "score", lambda spec, family, action, clip: {"pass": False, "rule": "x"})
    assert who() == []


def _made(monkeypatch, step, recorded, *, faults=0):
    """The sources of a step's candidates, and what the model was asked."""
    spec, asked = make_rig("humanoid", seed=4), []
    monkeypatch.setattr(D, "score", lambda spec, family, action, clip: {"pass": True, "rule": "x"})
    monkeypatch.setattr(D, "check", lambda spec, clip, action=None: {"faults": [{"fault": "leaps"}] * faults})

    def animate(spec, family, action, sentence, **_):
        asked.append(sentence)
        return {"clip": MotionClip.rest(spec, 60), "checked": True, "seed": 1}

    monkeypatch.setattr(D, "animate", animate)
    have = lambda spec, action, sentence: iter([(MotionClip.rest(spec, 60), {"source": "recording", "caption": sentence, "way_shown": True})] * (sentence in recorded))      # noqa: E731
    got = D.candidates(spec, step, references={}, rng=np.random.default_rng(0), on_rig={}, sample=lambda *a: None, captured=False, recorded=have)
    return [option.how["source"] for option in got], asked


def test_a_detail_is_taken_from_its_recording_and_a_plain_action_from_the_model(monkeypatch):
    clap = D.Step("gesture", sentence=CLAP, ruled=False, known=False)
    assert _made(monkeypatch, clap, {CLAP}) == (["recording"], [])                    # the model shows no clap: it is not even asked
    assert _made(monkeypatch, D.Step("gesture"), {CLAP, TALK}) == (["model"], [TALK])
    assert _made(monkeypatch, D.Step("gesture"), {TALK}, faults=1) == (["recording"], [TALK])      # no try came out clean
    assert _made(monkeypatch, D.Step("gesture"), set(), faults=1) == (["model"], [TALK])
    manner = D.Step("walk_forward", way="aeroplane")
    sentence = D.known_sentence("humanoid", "walk_forward", way="aeroplane")
    assert _made(monkeypatch, manner, {sentence}) == (["recording"], [])


def test_the_model_is_never_asked_what_only_a_recording_shows(monkeypatch):
    clap = D.Step("gesture", sentence=CLAP, ruled=False, known=False)
    sources, asked = _made(monkeypatch, clap, set())                                 # this body can take none of the recordings
    assert (sources, asked) == (["model"], [TALK])
    clap.known = True
    assert _made(monkeypatch, clap, set())[1] == [CLAP]


def test_where_the_recording_does_not_fit_the_model_is_asked_the_closest_sentence_it_knows(monkeypatch):
    """26 December: "kneels" was only a recording's sentence. On two of four bodies that did not come out, and they squatted."""
    KNEEL, DOWN = "A person kneels down on one knee.", "A person crouches down on one knee."
    near = lambda texts: np.array([[float("knee" in t), 0.3, 0.2 * ("crouches down" in t)] for t in texts])      # noqa: E731
    step = D.Step("crouch", words="crouches down upon a knee")
    said.phrase([step], "humanoid", {"humanoid": {"crouch": {"A person crouches.": 1.0, KNEEL: None}}}, near, {"crouch": {DOWN: 1.0}})
    assert (step.sentence, step.known, step.nearest, step.nearest_ruled) == (DOWN, False, KNEEL, False)
    assert _made(monkeypatch, step, {DOWN}) == (["recording"], [])
    assert _made(monkeypatch, step, set()) == (["model"], [KNEEL])


def test_the_picker_offers_the_recorded_sentences_and_marks_the_ones_the_model_does_not_know():
    same = lambda texts: np.array([[float("clap" in t), float("nod" in t), 0.1] for t in texts])      # noqa: E731
    taught, recorded = {"humanoid": {"gesture": {TALK: None, NOD: None}}, "bird": {}}, {"gesture": {CLAP: 0.0, NOD: 1.0}, "kick": {}}
    steps = [D.Step("gesture", words="clap your hands"), D.Step("gesture", words="nod")]
    said.phrase(steps, "humanoid", taught, same, recorded)
    assert [(s.sentence, s.known, s.ruled) for s in steps] == [(CLAP, False, False), (NOD, True, False)]
    alone = [D.Step("gesture", words="clap your hands")]
    said.phrase(alone, "humanoid", taught, same)
    assert alone[0].sentence == "" and said.offered(taught, None) is taught


def test_a_person_can_ask_for_the_model_alone(monkeypatch):
    from forge_motion.portable import Sampler

    bundle, seen = Sampler.__new__(Sampler), []
    bundle.taught, bundle._reader, bundle._other = {}, type("Reader", (), {"ask": None}), None
    bundle.recordings = type("Kept", (), {"sentences": staticmethod(lambda: {"gesture": {CLAP: 0.0}})})
    monkeypatch.setattr(D, "read_request", lambda *a, **k: [D.Step("gesture")])
    monkeypatch.setattr(D, "direct", lambda spec, steps, **how: seen.append(how["recordings"]) or {"steps": []})
    spec = make_rig("humanoid", seed=4)
    bundle.direct(spec, "clap")
    bundle.direct(spec, "clap", recordings=False)
    assert seen == [bundle.recordings, None]


def _cache(folder: Path):
    """Four training bodies, each with a clap (the left arm) and a nod (the right arm); one clap is a CMU take."""
    clips, skeletons = [], {}
    for n, source in enumerate((*B.BODIES, "cmu-mocap")):
        spec = make_rig("humanoid", seed=20 + n)
        np.savez(folder / f"s{n}.npz", spec_json=np.array(spec.model_dump_json()))
        skeletons[f"s{n}"] = {"file": f"s{n}.npz"}
        for caption, side in ((CLAP, "l"), (NOD, "r")):
            file = f"{source}-{side}.npy"
            np.save(folder / file, clip_features(spec, _raises_an_arm(spec, side)).astype(np.float32))
            clips.append({"family": "humanoid", "action": "gesture", "caption": caption, "source_id": source, "row_id": f"{source}-{side}", "file": file,
                          "performance_id": None, "mirrored": False, "split": "train", "skeleton": f"s{n}"})
    (folder / "index.json").write_text(json.dumps({"clips": clips, "skeletons": skeletons}), encoding="utf-8")
    rows = [{"row_id": c["row_id"], "rights": {"source_id": c["source_id"], "attribution": f"By {c['source_id']}", "licence": "CC BY 4.0", "terms_url": "u"}} for c in clips]
    (folder / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")


def test_only_recordings_that_may_be_handed_on_are_packed_each_with_its_credit(tmp_path):
    _cache(tmp_path)
    taught = {"gesture": {CLAP: None, NOD: None, "A person taunts.": None}}
    done = B.build(tmp_path, taught, tmp_path / "manifest.jsonl", tmp_path / R.FILE, workers=0, log=lambda *_: None)
    assert (done["sentences"], done["clips"], done["without"]) == (2, 2 * B.MOST, ["A person taunts."])
    kept = R.Recordings.beside(tmp_path)
    credits = {entry["credit"] for found in kept._by.values() for entry in found}
    assert len(credits) >= B.MOST and credits <= {f"By {source}" for source in B.BODIES}
    spec, clip = kept.clip(kept._by["gesture", NOD][0])
    assert np.ptp(_hand(spec, clip, "r")) > 0.3 > np.ptp(_hand(spec, clip, "l"))
    with pytest.raises(ValueError, match="No credit"):
        B.right_of({"row_id": "x|mirror", "source_id": "nobody"}, B.rights(tmp_path / "manifest.jsonl"))


def test_what_was_refused_by_eye_is_never_chosen_again(tmp_path):
    """A row, a pattern for one clip on many bodies, or a sentence. The next best row is taken in its place, to be looked at in turn."""
    _cache(tmp_path)
    make = lambda **more: B.build(tmp_path, {"gesture": {CLAP: None, NOD: None}}, tmp_path / "manifest.jsonl", tmp_path / R.FILE, workers=0, log=lambda *_: None, **more)      # noqa: E731
    rows = lambda: {sentence: [entry["row"] for entry in found] for (_, sentence), found in R.Recordings.beside(tmp_path)._by.items()}      # noqa: E731
    make()
    before = rows()
    every = {f"{source}-l" for source in B.BODIES}
    done = make(refused={before[CLAP][0]: "froze", NOD: "a squat"})
    assert set(rows()[CLAP]) == every - {before[CLAP][0]} and done["without"] == [NOD]
    make(refused={"*100style-?": "one clip on many bodies"})
    assert set(rows()[CLAP]) == every - {"100style-l"} and "100style-r" not in rows()[NOD]
    make(refused={f"{NOD} 100style-*": "only as a nod"})
    assert "100style-r" not in rows()[NOD] and set(rows()[CLAP]) == set(before[CLAP])
