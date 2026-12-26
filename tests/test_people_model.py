"""The people's model of a bundle (forge_motion/people.py): its frames, its training draw, its sampler and its place in the product."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

torch = pytest.importorskip("torch")

from forge_motion import people as P  # noqa: E402
from text2model_forge.articulation.contracts import ArticulationSpec  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def one_body() -> ArticulationSpec:
    """A person with toes whose joints rest without a turn, as the model's body does."""
    spec = make_rig("humanoid", seed=4)
    joints = [joint.model_copy(update={"rotation_xyzw": (0.0, 0.0, 0.0, 1.0)}) for joint in spec.joints]
    toes = [joint.model_copy(update={"joint_id": f"toe_{joint.semantic[-1]}", "parent_id": joint.joint_id, "semantic": f"toe_{joint.semantic[-1]}",
                                     "translation": (0.0, -0.12, -0.05)}) for joint in joints if joint.semantic in ("foot_l", "foot_r")]
    return spec.model_copy(update={"joints": [*joints, *toes]})


def a_turning_walk(body: P.Body, frames: int = 150) -> tuple[np.ndarray, np.ndarray]:
    """One step a second forward on a curve to the left, with a knee that bends."""
    time = np.arange(frames) / P.FPS
    turns = np.zeros((frames, len(body.ids), 4))
    turns[..., 3] = 1
    angle = 0.6 * time
    turns[:, 0, 2], turns[:, 0, 3] = np.sin(angle / 2), np.cos(angle / 2)
    knee, bend = body.parts.index("calf_l"), 0.4 + 0.4 * np.sin(6 * time)
    turns[:, knee, 0], turns[:, knee, 3] = np.sin(bend / 2), np.cos(bend / 2)
    way = np.stack([np.sin(angle), -np.cos(angle), np.zeros(frames)], 1)
    return turns, np.cumsum(way / P.FPS, 0) + [0.4, -0.2, 0.0]


def test_a_recording_comes_back_from_the_models_frames():
    body = P.Body(one_body())
    turns, roots = a_turning_walk(body)
    frames = body.frames(turns, roots)
    assert frames.shape == (150, body.channels)
    assert frames[:, 3] == pytest.approx(0.6, abs=0.35) and frames[20:-20, 3] == pytest.approx(0.6, abs=1e-3)       # to the left is positive
    assert frames[20:-20, 1] == pytest.approx(-1.0, abs=0.02)                                                        # forward is -y
    clip = body.clip(frames)
    there, back = body.places(turns, roots), body.places(clip.rotations, clip.root_translation)
    assert np.allclose(np.diff(there[:, 0, 2]), np.diff(back[:, 0, 2]), atol=1e-4)
    reach = [np.linalg.norm(at[:, body.parts.index("foot_l")] - at[:, 0], axis=1) for at in (there, back)]
    assert np.allclose(*reach, atol=1e-4)
    gone = [np.linalg.norm(at[-1, 0] - at[0, 0]) for at in (there, back)]
    assert gone[0] == pytest.approx(gone[1], abs=0.05)


def test_a_body_with_turned_joints_or_without_toes_is_refused():
    spec = one_body()
    turned = spec.model_copy(update={"joints": [j.model_copy(update={"rotation_xyzw": (0.0, 0.0, 0.7071068, 0.7071068)}) if j.semantic == "head" else j
                                                for j in spec.joints]})
    with pytest.raises(ValueError, match="without a turn"):
        P.Body(turned)
    bare = spec.model_copy(update={"joints": [j.model_copy(update={"semantic": None}) if j.semantic == "toe_l" else j for j in spec.joints]})
    with pytest.raises(ValueError, match="toe_l"):
        P.Body(bare)


def test_the_training_draw_covers_the_levels_where_the_course_is_settled():
    """25 December: with 2% of the samples below 0.1, "sits down" and "stands up" gave the same clip for the same start noise."""
    torch.manual_seed(0)
    drawn = P.levels(200_000)
    assert drawn.min() > 0 and drawn.max() < 1
    assert (drawn < 0.1).float().mean() > 0.2 and (drawn < 0.05).float().mean() > 0.1
    assert (drawn > 0.5).float().mean() > 0.15                                             # and the fine work is not starved for it
    weight = P.importance(torch.linspace(0, 1, 101))
    assert weight.min() > 0.5 and weight.max() == pytest.approx(6.25, abs=0.01)


class Pull(torch.nn.Module):
    """A net that answers 1 when it hears the words and 0 when it does not, and keeps what it was asked."""

    def __init__(self):
        super().__init__()
        self.inp, self.levels, self.clips = torch.nn.Linear(5, 5), [], []

    def forward(self, x, t, words, mask, drop=None):
        self.levels.append(float(t[0]))
        self.clips.append(x[:1].clone())
        return torch.where(drop[:, None, None], 0.0, 1.0).expand_as(x).clone()


def test_the_words_do_not_pull_harder_while_the_course_is_settled():
    """Pulling from the first step on turned a person by twice the angle of the recordings."""
    net = Pull()
    end = P.sample(net, torch.zeros(1, 3, 513), torch.ones(1, 3, dtype=torch.bool), [1], frames=7, steps=24, cfg=3.0)
    levels = [*net.levels, 1.0]
    assert levels[0] == 0 and (np.diff(levels, n=2) > 0).all()                              # the first steps are the smallest
    # What the sampler aimed at in each step, read back from how far the clip went: 1 is what the words say, 3 is three times as hard.
    clips = [*net.clips, end]
    aims = [float((x + (after - x) * (1 - now) / (then - now)).mean()) for x, after, now, then in zip(clips, clips[1:], levels, levels[1:])]
    early, late = ([aim for aim, now in zip(aims, levels) if test(now)] for test in (lambda now: now < 0.2, lambda now: 0.2 <= now < 0.85))
    assert len(early) > 8 and early == pytest.approx([1.0] * len(early), abs=1e-3)
    assert len(late) > 8 and late == pytest.approx([3.0] * len(late), abs=1e-3)
    assert aims[-1] == pytest.approx(1.0, abs=1e-3)                                         # and the last touches are the plain ones


def a_small_model(taught=None) -> P.People:
    torch.manual_seed(3)
    body = P.Body(one_body())
    net = P.PeopleNet(body.channels, dim=32, depth=2, heads=2)
    torch.nn.init.normal_(net.out.weight, std=0.02)                                         # a net that was never trained answers nothing at all
    return P.People(net, body, {320: 1, 2533: 2}, np.linspace(0, 1, body.channels, dtype=np.float32), np.full(body.channels, 0.5, np.float32), taught)


def test_a_bundle_keeps_the_model_its_scales_and_its_words(tmp_path):
    model = a_small_model({"wave": {"A person waves.": 1.0}})
    words, mask = torch.zeros(2, 4, 513), torch.ones(2, 4, dtype=torch.bool)
    words[1, 2, -1] = 2
    model.save(tmp_path)
    again = P.People.beside(tmp_path, model.body.spec)
    assert torch.equal(P.sample(model.net, words, mask, [1, 1], steps=3), P.sample(again.net, words, mask, [1, 1], steps=3))
    assert np.array_equal(again.mean, model.mean) and np.array_equal(again.std, model.std)
    assert again.table == model.table and again.taught == model.taught
    assert P.People.beside(tmp_path / "nothing", None) is None
    with pytest.raises(ValueError, match="body.json"):
        P.People.beside(tmp_path, None)
    known = json.loads((tmp_path / P.SETTINGS).read_text(encoding="utf-8"))
    (tmp_path / P.SETTINGS).write_text(json.dumps(known | {"format": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        P.People.beside(tmp_path, model.body.spec)


def test_a_checkpoint_goes_into_a_bundle_from_the_command_line(monkeypatch, tmp_path):
    model, cache, bundle = a_small_model(), tmp_path / "cache", tmp_path / "bundle"
    cache.mkdir()
    bundle.mkdir()
    torch.save({"ema": model.net.state_dict(), "step": 7, "d": 32, "depth": 2, "heads": 2}, tmp_path / "ema.pt")
    (cache / "vocab.json").write_text('{"320": 1}', encoding="utf-8")
    np.save(cache / "mean.npy", model.mean)
    np.save(cache / "std.npy", model.std)
    (tmp_path / "taught.json").write_text('{"wave": {"A person waves.": 1.0}}', encoding="utf-8")
    (bundle / "body.json").write_text(model.body.spec.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["people", "--checkpoint", str(tmp_path / "ema.pt"), "--cache", str(cache), "--taught", str(tmp_path / "taught.json"),
                                      "--bundle", str(bundle)])
    P.main()
    there = P.People.beside(bundle, model.body.spec)
    assert there.table == {320: 1} and there.taught == {"wave": {"A person waves.": 1.0}}
    assert torch.equal(there.net.out.weight, model.net.out.weight)


def test_a_words_number_goes_along_with_its_state():
    states, tokens = np.ones((2, 3, 512), np.float16), np.array([[49406, 320, 7, 0], [49406, 2533, 320, 0]])
    out = P.numbered(states, tokens, {320: 1, 2533: 2})
    assert out.shape == (2, 3, 513) and out[..., -1].tolist() == [[0, 1, 0], [0, 2, 1]] and (out[..., :-1] == 1).all()


def test_a_request_is_read_without_openais_package_and_each_sentence_once(monkeypatch):
    """26 December: the people's model imported OpenAI's ``clip``, which is on no index. Whoever installed the release got an error for
    the first request, and this machine, which has the package, showed nothing."""
    transformers = pytest.importorskip("transformers")
    from forge_motion import data as D

    monkeypatch.setitem(sys.modules, "clip", None)                                           # as on a computer that never had it
    try:
        transformers.CLIPTokenizer.from_pretrained(D.CLIP_TRANSFORMERS, local_files_only=True)
    except OSError:
        pytest.skip("CLIP's tokenizer is not on this machine")
    tokens = D.clip_tokens(["A person waves.", "&amp; so on"])
    assert tokens.shape == (2, 77) and tokens[0, :3].tolist() == [49406, 320, 2533] and tokens[0, 5] == 49407 and not tokens[0, 6:].any()
    assert tokens[1, 1] == D.clip_tokens(["& so on"])[0, 1]                                  # cleaned as that package cleans a text
    read = []
    monkeypatch.setattr(D, "embed_text_tokens", lambda texts, device="cpu": (read.append(list(texts)) or np.ones((len(texts), 6, 512), np.float16),
                                                                               np.full(len(texts), 6)))
    model = a_small_model()
    made = model.clips(["A person waves."] * 2, [1, 2], steps=2)
    again = model.clips(["A person waves.", "A person walks."], [1, 3], steps=2)
    assert [clip.frames for clip in made + again] == [P.FRAMES] * 4 and read == [["A person waves."], ["A person walks."]]
    assert np.array_equal(made[0].rotations, again[0].rotations)                             # the same sentence and number, the same motion


def test_clip_is_loaded_once_for_a_process_and_without_the_loaders_report(monkeypatch):
    """26 December: a request of two actions loaded 600 MB twice, and each time the loader printed thirty lines of "UNEXPECTED"."""
    transformers = pytest.importorskip("transformers")
    from forge_motion import data as D

    loads = []

    class Loaded:
        def eval(self):
            return self

        def to(self, device):
            return self

    def loading(name):
        return classmethod(lambda cls, *args, **kwargs: loads.append((name, transformers.utils.logging.get_verbosity())) or Loaded())

    monkeypatch.setattr(transformers.CLIPTokenizer, "from_pretrained", loading("Tokenizer"))
    monkeypatch.setattr(transformers.CLIPTextModelWithProjection, "from_pretrained", loading("Model"))
    monkeypatch.setattr(D, "_CLIP_LOADED", {})
    before = transformers.utils.logging.get_verbosity()
    first = D._clip_through_transformers("cpu")
    assert D._clip_through_transformers("cpu") is first
    assert loads == [("Tokenizer", transformers.logging.ERROR), ("Model", transformers.logging.ERROR)]
    assert transformers.utils.logging.get_verbosity() == before


def test_the_product_asks_the_peoples_model_for_people_and_for_nobody_else(monkeypatch):
    from forge_motion import animate as A
    from forge_motion import direct as D
    from forge_motion.portable import Sampler
    from text2model_forge.articulation.motion import MotionClip

    asked, elsewhere = [], []
    bundle = Sampler.__new__(Sampler)
    bundle._reader = type("Reader", (), {"ask": staticmethod(lambda *a: {})})
    bundle.people = a_small_model()
    bundle.people.clips = lambda prompts, seeds: [asked.append((p, s)) or MotionClip.rest(bundle.people.body.spec, 120) for p, s in zip(prompts, seeds)]
    bundle.sample_batch = lambda requests, cfg=3.0: [elsewhere.append(r["spec"]) or MotionClip.rest(r["spec"], 120) for r in requests]
    monkeypatch.setattr(D, "read_request", lambda text, family, ask, holding=(): [D.Step("wave")])
    for module in (D, A):
        monkeypatch.setattr(module, "score", lambda spec, family, action, clip: {"pass": True, "rule": "x"})
    person = make_rig("humanoid", seed=7)
    made = bundle.direct(person, "wave", own_body=False, seed=5)
    assert asked and not elsewhere and asked[0][1] == 5
    assert made["clip"].joint_ids == [joint.joint_id for joint in person.joints]              # handed over on the person's own body
    asked.clear()
    bundle.direct(person, "wave")                                                             # a body that keeps its own hold
    bundle.direct(make_rig("quadruped", seed=2), "wave", own_body=False)
    assert elsewhere and not asked


def test_a_person_who_rests_with_bent_arms_gets_the_peoples_model_too():
    """25 December: such a person went to the older model on its own skeleton and all but stood still when asked to walk."""
    from forge_motion.portable import holds_its_arms, made_on_itself

    person = make_rig("humanoid", seed=4)
    bent = person.model_copy(update={"joints": [j.model_copy(update={"translation": (0.0, -0.25, 0.0)}) if j.semantic == "hand_r" else j for j in person.joints]})
    assert holds_its_arms(bent) and not made_on_itself(bent, people=object())
    assert made_on_itself(bent, people=None) and not made_on_itself(person, people=None)        # the older model alone: as before
    assert made_on_itself(make_rig("quadruped", seed=2), people=object())
