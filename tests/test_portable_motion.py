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


def test_cpu_sampler_generates_only_the_seeds_tried_by_the_gate(monkeypatch):
    from forge_motion import animate, deliver, portable

    spec = make_rig("bird", seed=31)
    sampler = object.__new__(portable.Sampler)
    sampler.device = "cpu"
    tried = []

    def samples(requests):
        clips = []
        for req in requests:
            tried.append(req["seed"])
            clip = MotionClip.rest(spec, frames=3)
            clip.name = str(req["seed"])
            clips.append(clip)
        return clips

    monkeypatch.setattr(sampler, "sample_batch", samples)
    monkeypatch.setattr(deliver, "finish_for_delivery", lambda spec, action, clip: clip)
    monkeypatch.setattr(animate, "score", lambda spec, family, act, clip: {"rule": "test", "pass": clip.name == "2"})
    result = sampler.animate(spec, "A bird takes off.", "take_off", (1, 2, 3))
    assert result["checked"] and result["seed"] == 2 and tried == [1, 2]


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


def test_the_command_gives_a_named_action_as_many_tries_as_the_product_does(monkeypatch, tmp_path):
    """23 December: the command stopped at three tries where the product's typed requests take eight (254 against 272 of 280 requests)."""
    from forge_motion import animate, direct, portable

    spec = make_rig("bird", seed=31)
    rig = tmp_path / "bird.json"
    rig.write_text(spec.model_dump_json(), encoding="utf-8")
    asked = []

    class SamplerStub:
        def animate(self, spec, prompt, action, seeds):
            asked.append(tuple(seeds))
            return {"clip": MotionClip.rest(spec, frames=8), "source": "model", "checked": True}

    monkeypatch.setattr(portable, "Sampler", lambda *args: SamplerStub())
    monkeypatch.setattr(sys, "argv", ["forge-motion", "sample", "--model", str(tmp_path), "--rig", str(rig), "--action", "take_off", "--seed", "5",
                                      "--prompt", "A bird takes off.", "--out", str(tmp_path / "clip.npz")])
    portable.main()
    assert asked == [tuple(range(5, 13))] and direct.MODEL_TRIES == animate.MODEL_TRIES == 8
