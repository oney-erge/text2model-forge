from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.portable import skeleton_glb  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def test_raw_sampling_skips_action_reader(monkeypatch, tmp_path):
    from forge_motion import make_motion, portable

    spec = make_rig("bird", seed=31)
    rig = tmp_path / "bird.json"
    rig.write_text(spec.model_dump_json(), encoding="utf-8")
    out = tmp_path / "clip.npz"

    class SamplerStub:
        def sample_batch(self, requests):
            return [MotionClip.rest(requests[0]["spec"], frames=8)]

    def unexpected_lookup(*args):
        pytest.fail("Raw sampling called the action reader")

    monkeypatch.setattr(portable, "Sampler", lambda *args: SamplerStub())
    monkeypatch.setattr(make_motion, "action_of", unexpected_lookup)
    monkeypatch.setattr(sys, "argv", ["forge-motion", "sample", "--raw", "--model", str(tmp_path),
                                      "--rig", str(rig), "--prompt", "A new movement.", "--out", str(out)])
    portable.main()
    assert MotionClip.load(out).frames == 8


def test_unrecognised_checked_prompt_reports_usage_before_loading_weights(monkeypatch, tmp_path, capsys):
    from forge_motion import portable

    rig = tmp_path / "bird.json"
    rig.write_text(make_rig("bird", seed=31).model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["forge-motion", "sample", "--model", str(tmp_path),
                                      "--rig", str(rig), "--prompt", "Hello there.", "--out", str(tmp_path / "a.glb")])
    with pytest.raises(SystemExit) as exc:
        portable.main()
    assert exc.value.code == 2
    assert "--action" in capsys.readouterr().err


def _bundle(spec, monkeypatch, passes, *, device="cpu", faults=lambda clip: 0):
    """A bundle whose clips are named by their seed; ``passes`` says which the rule takes."""
    from forge_motion import animate, check, direct, portable

    sampler, tried = object.__new__(portable.Sampler), []
    sampler.device, sampler._reader, sampler._other, sampler.taught = device, None, None, {}

    def samples(requests):
        clips = [MotionClip.rest(spec, frames=60) for _ in requests]
        for clip, request in zip(clips, requests):
            clip.name = str(request["seed"])
            tried.append((request["prompt"], request["seed"]))
        return clips

    monkeypatch.setattr(sampler, "sample_batch", samples)
    monkeypatch.setattr(direct, "finish_for_delivery", lambda spec, action, clip: clip)
    monkeypatch.setattr(animate, "score", lambda spec, family, action, clip: {"rule": "test", "pass": passes(clip)})
    monkeypatch.setattr(check, "check", lambda spec, clip, action=None: {"faults": [{"fault": "x"}] * faults(clip)})
    monkeypatch.setattr(check, "unclear", lambda *_: 0.0)
    return sampler, tried


def test_a_processor_makes_no_try_after_the_first_faultless_one(monkeypatch):
    spec = make_rig("bird", seed=31)
    sampler, tried = _bundle(spec, monkeypatch, lambda clip: clip.name != "1", faults=lambda clip: int(clip.name == "2"))
    made = sampler.direct(spec, "A bird takes off.", action="take_off")
    assert made["steps"][0]["seed"] == 3 and [seed for _, seed in tried] == [1, 2, 3]        # 1 fails the rule, 2 has a fault, 3 is clean
    on_card, together = _bundle(spec, monkeypatch, lambda clip: clip.name != "1", device="cuda", faults=lambda clip: int(clip.name == "2"))
    assert on_card.direct(spec, "A bird takes off.", action="take_off")["steps"][0]["seed"] == 3 and len(together) == 8
    never, all_tried = _bundle(spec, monkeypatch, lambda clip: True, faults=lambda clip: 9 - int(clip.name))
    assert never.direct(spec, "A bird takes off.", action="take_off")["steps"][0]["seed"] == 8 and len(all_tried) == 8      # the fewest faults


def test_a_named_action_is_asked_in_a_taught_sentence_and_the_seed_counts(monkeypatch):
    """24 December: a named action was asked in the person's raw words, and every --seed gave a sentence the same clip."""
    from forge_motion import direct, said

    spec = make_rig("humanoid", seed=4)
    sampler, tried = _bundle(spec, monkeypatch, lambda clip: True)
    sampler.direct(spec, "boot him in the ribs", action="kick")
    sampler.direct(spec, "boot him in the ribs", action="kick", seed=9)
    assert tried == [(direct.known_sentence("humanoid", "kick"), 1), (direct.known_sentence("humanoid", "kick"), 9)]
    sampler.taught = {"humanoid": {"kick": {"A person kicks as if kicking a ball with the right foot.": 1.0}}}
    monkeypatch.setattr(said, "closest", lambda words, action, plain, taught, *_, **how: taught[0])
    sampler.direct(spec, "score the penalty", action="kick")
    assert tried[-1][0].endswith("kicking a ball with the right foot.")
    with pytest.raises(ValueError, match="no action of this body; it has .*kick"):
        sampler.direct(spec, "anything", action="moonwalk")


def test_glb_contains_model_rig_and_animated_root(tmp_path: Path) -> None:
    spec = make_rig("bird", seed=31)
    clip = MotionClip.rest(spec, frames=8)
    clip.root_translation[:, 2] = np.arange(8) * 0.1
    path = tmp_path / "motion.glb"
    skeleton_glb(spec, clip, path)
    data = path.read_bytes()
    magic, version, size, json_size, chunk = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, size, chunk) == (b"glTF", 2, len(data), b"JSON")
    document = json.loads(data[20:20 + json_size])
    animation, = document["animations"]
    translation, = [c for c in animation["channels"] if c["target"]["path"] == "translation"]
    node = document["nodes"][translation["target"]["node"]]
    root = next(j for j in spec.joints if j.parent_id is None)
    assert node["name"] == root.joint_id
    accessor = document["accessors"][animation["samplers"][translation["sampler"]]["output"]]
    view = document["bufferViews"][accessor["bufferView"]]
    actual = np.frombuffer(data, dtype="<f4", offset=28 + json_size + view["byteOffset"],
                           count=accessor["count"] * 3).reshape(-1, 3)
    np.testing.assert_allclose(actual, clip.root_translation + np.asarray(root.translation), atol=1e-6)


def test_the_product_samples_a_release_bundle_as_it_does_a_training_run(tmp_path, monkeypatch) -> None:
    from forge_motion import make_motion, portable

    (tmp_path / "model.safetensors").write_bytes(b"")
    asked = []

    class Bundle:
        def __init__(self, folder, device):
            asked.append((folder, device))

        def sample_batch(self, requests, cfg):
            asked.append((requests[0]["prompt"], requests[0]["seed"], requests[0]["props"], cfg))
            return ["a clip"]

    monkeypatch.setattr(portable, "Sampler", Bundle)
    sample = make_motion.model_sampler(tmp_path, "cpu")
    assert sample("a rig", "A person waves.", 7, "wave", [{"category": "sword"}]) == "a clip"
    assert asked == [(tmp_path, "cpu"), ("A person waves.", 7, [{"category": "sword"}], 3.0)]


def test_a_bundle_animates_from_the_model_alone_whatever_lies_on_this_machine(monkeypatch) -> None:
    # 23 December: on the machine that made it, the stand-alone command quietly answered with stored captures.
    from forge_motion import direct as D
    from forge_motion.portable import Sampler
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.learn.synth.rigs import make_rig

    spec, asked = make_rig("humanoid", seed=4), []
    bundle = Sampler.__new__(Sampler)
    bundle._reader = type("Reader", (), {"ask": staticmethod(lambda *a: {})})
    bundle.sample_batch = lambda requests, cfg=3.0: [asked.append(r["prompt"]) or MotionClip.rest(r["spec"], 120) for r in requests]
    monkeypatch.setattr(D, "read_request", lambda text, family, ask, holding=(): [D.Step("walk_forward"), D.Step("wave", meanwhile="punch")])
    monkeypatch.setattr(D, "captured_rows", lambda: (_ for _ in ()).throw(AssertionError("the stored captures were read")))
    monkeypatch.setattr(D, "score", lambda spec, family, action, clip: {"pass": True, "rule": "x"})
    made = bundle.direct(spec, "walk and wave")
    assert asked and {step.get("source") for step in made["steps"] if step["made"]} <= {"model"}


def test_a_persons_character_is_animated_on_a_body_the_model_learned_and_the_motion_moved_onto_it(monkeypatch) -> None:
    """24 December: asked for characters it had never seen, the model left the arms of a ranger that rests in a T spread through a walk,
    and laid an orc down to walk. On a body it learned the same requests looked right, and the solver that moves the recordings
    moved them over."""
    from forge_motion import animate as A
    from forge_motion import direct as D
    from forge_motion.manifest import fixture_rigs
    from forge_motion.portable import Sampler, holds_its_arms

    spec, bodies = make_rig("humanoid", seed=4), []
    bundle = Sampler.__new__(Sampler)
    bundle._reader = type("Reader", (), {"ask": staticmethod(lambda *a: {})})
    bundle.sample_batch = lambda requests, cfg=3.0: [bodies.append(r["spec"]) or MotionClip.rest(r["spec"], 120) for r in requests]
    monkeypatch.setattr(D, "read_request", lambda text, family, ask, holding=(): [D.Step("wave")])
    for module in (D, A):
        monkeypatch.setattr(module, "score", lambda spec, family, action, clip: {"pass": True, "rule": "x"})
    made = bundle.direct(spec, "wave", own_body=False)
    assert bodies and all(body is fixture_rigs()[1][1] for body in bodies)                       # made on the body it learned
    assert made["clip"].joint_ids == [joint.joint_id for joint in spec.joints]                    # and handed over on the person's own
    bodies.clear()
    bundle.bodies = {"": make_rig("humanoid", seed=9), "dance": make_rig("humanoid", seed=10)}
    bundle.direct(spec, "wave", own_body=False)
    assert bodies and all(body is bundle.bodies[""] for body in bodies)                           # the bundle's own body, where it has one
    bodies.clear()
    monkeypatch.setattr(D, "read_request", lambda text, family, ask, holding=(): [D.Step("dance")])
    bundle.direct(spec, "dance", own_body=False)
    assert bodies and all(body is bundle.bodies["dance"] for body in bodies)                      # an action taught on other skeletons: on one of those
    bodies.clear()
    bundle.direct(spec, "wave")
    assert bodies and all(body is spec for body in bodies)                                        # a body of its own, as before
    bent = spec.model_copy(update={"joints": [j.model_copy(update={"translation": (0.0, -0.25, 0.0)}) if j.semantic == "hand_r" else j for j in spec.joints]})
    assert not holds_its_arms(spec) and holds_its_arms(bent)                                      # a forearm held forward: it holds something


def test_a_walk_taught_in_a_curve_goes_straight_on_the_persons_character(monkeypatch) -> None:
    """26 December: the styled walks were recorded in a round, and a straight one was asked for."""
    from forge_motion import direct as D
    from forge_motion.portable import Sampler

    spec, body = make_rig("humanoid", seed=4), make_rig("humanoid", seed=9)
    SAD = "A person walks forward, sadly, turning left."
    way = np.linspace(0, np.pi / 2, 120)

    def clips(sentences, seeds):
        clip = MotionClip.rest(body, 120)
        clip.root_translation[:, 0] += 2 * (1 - np.cos(way))
        clip.root_translation[:, 1] -= 2 * np.sin(way)
        return [clip for _ in seeds]

    def bend(clip) -> float:
        """How far the way of the last second points from the way of the first."""
        a, b = clip.root_translation[30, :2] - clip.root_translation[0, :2], clip.root_translation[-1, :2] - clip.root_translation[-31, :2]
        return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))

    bundle = Sampler.__new__(Sampler)
    bundle._reader = type("Reader", (), {"ask": staticmethod(lambda *a: {})})
    bundle.people = type("People", (), {"body": type("Body", (), {"spec": body}), "clips": staticmethod(clips),
                                        "taught": {"walk_forward": {"A person walks forward.": 1.0, SAD: 1.0}}})
    given = []
    monkeypatch.setattr(D, "direct", lambda spec, steps, *, sample, **k: given.append(sample(spec, steps[0].sentence or steps[0].nearest, 1)) or {})
    for words in ("walks sadly", "walks sadly, turning left"):
        step = D.Step("walk_forward", words=words, sentence=SAD)
        monkeypatch.setattr(D, "read_request", lambda *a, step=step, **k: [step])
        monkeypatch.setattr("forge_motion.said.phrase", lambda *a, **k: None)
        bundle.direct(spec, words, own_body=False)
    straight, round_ = map(bend, given)
    assert straight < 15 and round_ > 50


def test_the_command_hands_a_named_action_and_the_seed_to_the_director(monkeypatch, tmp_path, capsys):
    """23 December: the command stopped at three tries where the product's typed requests take eight (254 against 272 of 280 requests)."""
    from forge_motion import animate, direct, portable

    spec = make_rig("bird", seed=31)
    rig = tmp_path / "bird.json"
    rig.write_text(spec.model_dump_json(), encoding="utf-8")
    asked = []

    class SamplerStub:
        def direct(self, spec, prompt, *, seed, reader_model, action, recordings, own_body):
            assert own_body                                         # a creature, and a skeleton of the Forge's own: made on itself
            asked.append((prompt, seed, action))
            if action == "moonwalk":
                raise ValueError("'moonwalk' is no action of this body")
            return {"clip": MotionClip.rest(spec, frames=8), "steps": [{"action": action, "made": True}]}

    monkeypatch.setattr(portable, "Sampler", lambda *args: SamplerStub())
    command = ["forge-motion", "sample", "--model", str(tmp_path), "--rig", str(rig), "--seed", "5", "--prompt", "A bird takes off.", "--out", str(tmp_path / "clip.npz"), "--action"]
    monkeypatch.setattr(sys, "argv", [*command, "take_off"])
    portable.main()
    assert asked == [("A bird takes off.", 5, "take_off")] and direct.MODEL_TRIES == animate.MODEL_TRIES == 8
    monkeypatch.setattr(sys, "argv", [*command, "moonwalk"])
    with pytest.raises(SystemExit):
        portable.main()
    assert "no action of this body" in capsys.readouterr().err


def test_a_request_that_nobody_taught_is_made_as_the_nearest_action_and_the_person_is_told(monkeypatch, tmp_path, capsys) -> None:
    """23 December: "do a backflip" came back as a clean walk backward, and nothing said so (14 of 19 such requests)."""
    from forge_motion import direct as D, portable
    from forge_motion.portable import Sampler
    from forge_motion.reader_small import OTHER, SmallReader

    spec = make_rig("humanoid", seed=4)
    bundle = Sampler.__new__(Sampler)
    bundle._reader = type("Reader", (), {"ask": staticmethod(lambda *a: {})})
    bundle.sample_batch = lambda requests, cfg=3.0: [MotionClip.rest(r["spec"], 120) for r in requests]
    monkeypatch.setattr(D, "read_request", lambda text, family, ask, holding=(): [D.Step("idle")])
    monkeypatch.setattr(D, "score", lambda spec, family, action, clip: {"pass": True, "rule": "x"})
    reads = {"do a backflip": OTHER, "stand still": "idle"}
    other = SmallReader.__new__(SmallReader)
    other.actions = ["idle", OTHER]
    other.classify = lambda family, texts, allowed=None: [(reads[text], 0.9) for text in texts]
    bundle._other = other
    assert "not_taught" not in bundle.direct(spec, "stand still")
    told = bundle.direct(spec, "do a backflip")
    assert "idle" in told["not_taught"] and told["steps"][0]["made"]                         # still made, and said
    bundle._other = None
    assert "not_taught" not in bundle.direct(spec, "do a backflip")                           # a bundle without the second reader says nothing
    without = SmallReader.__new__(SmallReader)
    without.actions, without.classify = ["idle"], other.classify
    assert without.not_taught("humanoid", "do a backflip") is False                           # nor does a reader without the class
    rig = tmp_path / "person.json"
    rig.write_text(spec.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(portable, "Sampler", lambda *args: bundle)
    bundle._other = other
    (tmp_path / "reader").mkdir()
    (tmp_path / "reader/reader.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["forge-motion", "sample", "--model", str(tmp_path), "--rig", str(rig), "--prompt", "do a backflip", "--out", str(tmp_path / "a.npz")])
    portable.main()
    shown = capsys.readouterr()
    assert "note:" in shown.err and "not_taught" in shown.out and json.loads(shown.out)["faults"] == []
    bundle.direct = lambda spec, prompt, seed=0, reader_model=None, action=None, recordings=True, own_body=True: {"clip": None, "steps": [{"action": "idle", "made": False}],      # no try passes:
                                                                     "not_taught": "not an action this model was taught"}             # both are still said
    with pytest.raises(SystemExit) as stopped:
        portable.main()
    failed = capsys.readouterr().err
    assert stopped.value.code == 1 and "note:" in failed and "read as: idle" in failed and "--action" in failed


def test_a_language_model_reads_the_request_when_one_is_named(monkeypatch) -> None:
    """23 December: on the reserved sentences the 9B named 32 of 32 creature actions where the bundle's reader named 24."""
    from forge_motion import direct as D
    from forge_motion.portable import Sampler

    spec, asked = make_rig("humanoid", seed=4), []
    bundle = Sampler.__new__(Sampler)
    bundle._reader = bundle._other = None                                                   # a bundle without its own reader can still be asked this way
    bundle.sample_batch = lambda requests, cfg=3.0: [MotionClip.rest(r["spec"], 120) for r in requests]
    monkeypatch.setattr(D, "ask_ollama", lambda system, user, schema, model="?", **more: asked.append(model) or {"holding": [], "steps": [{"action": "idle", "times": 1}]})
    monkeypatch.setattr(D, "score", lambda spec, family, action, clip: {"pass": True, "rule": "x"})
    made = bundle.direct(spec, "wait there", reader_model="qwen3.5:9b")
    assert asked == ["qwen3.5:9b"] and made["steps"][0]["action"] == "idle"
    with pytest.raises(ValueError, match="no reader"):
        bundle.direct(spec, "wait there")
