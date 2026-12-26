"""The taught sentence a request is asked with, and clips of actions no rule can read (24 December)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import animate as A  # noqa: E402
from forge_motion import direct as D  # noqa: E402
from forge_motion import said  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

KICKS = ["A person throws two front kicks in a row with the left foot.", "A person throws a high roundhouse kick with the right foot.",
         "A person throws a high roundhouse kick with the left foot.", "A person kicks as if kicking a ball with the right foot."]


def by_words(texts):
    """Stands in for the sentence encoder: texts are close when they share words."""
    words = sorted({w for t in texts for w in t.lower().strip(".").split()})
    rows = np.array([[float(w in t.lower().strip(".").split()) for w in words] for t in texts])
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_the_closest_sentence_keeps_the_side_the_thing_and_the_count_of_the_request():
    pick = lambda text: said.closest(text, "kick", "A person kicks.", KICKS, by_words)  # noqa: E731
    assert pick("a high roundhouse kick with the left foot") == KICKS[2]
    assert pick("a high roundhouse kick with the right leg") == KICKS[1]
    assert pick("two front kicks with the left foot") == KICKS[0]
    assert pick("a front kick with the left foot") != KICKS[0]                      # one kick was asked for, not two
    assert pick("kicking a ball") == KICKS[3]
    assert pick("dance all night") == "A person kicks."                             # nothing is closer: the plain sentence stays


@pytest.mark.parametrize("request_, action, sentence, fits", [
    ("slash with the sword", "attack_strike", "A person slashes with two swords.", False),
    ("raise your shield", "block", "A person blocks with a shield, holding a sword in the left hand.", True),
    ("block the blow", "block", "A person blocks with a shield, holding a sword in the left hand.", False),
    ("shoved from the left", "hit_react", "A person is pushed from the right and staggers to the left.", False),
    ("shoved from the left", "hit_react", "A person is pushed from the left and staggers to the right.", True),
    ("flinch", "hit_react", "A person is pushed from the left and staggers to the right.", False),
    ("is pushed", "hit_react", "A person is pushed from the left and staggers to the right.", False),
    ("is pushed", "hit_react", "A person is pushed from behind and staggers forward.", True),
    ("is pushed", "hit_react", "A person is pushed hard from behind and staggers forward.", False),
    ("is shoved hard", "hit_react", "A person is pushed hard from behind and staggers forward.", True),
    ("is pushed from behind", "hit_react", "A person is pushed from behind on the left and staggers forward and to the right.", False),
    ("is shoved to the side", "hit_react", "A person is pushed from the left and staggers to the right.", True),
    ("falls asleep", "lie", "A person lies down on the back.", True),
    ("The boxer kicks.", "kick", "A person walks slowly forward, carrying a box in both hands.", False),
])
def test_a_sentence_that_says_something_else_is_never_asked(request_, action, sentence, fits):
    assert said.may_say(sentence, request_, action, "A person acts.") is fits


def test_a_style_taught_in_a_curve_is_asked_for_a_straight_walk_and_a_round_one_has_no_rule():
    """26 December: "walks sadly" is known as "walks forward, sadly, turning left". The rule of a walk wants a straight one, so all eight
    tries were refused and the plain walk was handed over."""
    SAD, PLAIN = "A person walks forward, sadly, turning left.", "A person walks forward."
    taught = {"humanoid": {"walk_forward": {PLAIN: 1.0, SAD: 1.0}}}
    near = lambda texts: np.array([[float("sad" in t), 0.3, 0.2 * ("left" in t)] for t in texts])      # noqa: E731
    on, round_ = D.Step("walk_forward", words="walks sadly"), D.Step("walk_forward", words="walks sadly, turning left")
    said.phrase([on, round_], "humanoid", taught, near)
    assert (on.sentence, on.ruled) == (SAD, True) and said.in_a_curve(SAD, on)                    # the curve is taken out, then the rule judges
    assert (round_.sentence, round_.ruled) == (SAD, False) and not said.in_a_curve(SAD, round_)   # asked to go round: left as it is
    assert not said.in_a_curve(PLAIN, on) and not said.in_a_curve(SAD, D.Step("turn", words="turns sadly")) and not said.in_a_curve("", on)


@pytest.mark.parametrize("text", ["walks tiredly forward", "a tired man walks", "walks wearily", "walks, exhausted"])
def test_a_tired_walk_is_read_as_one_however_it_is_said(text):
    """26 December: "tiredly" was no style, and four characters walked as if fresh."""
    assert D.style_of(text) == "tired"


def test_each_step_is_asked_with_its_own_words(monkeypatch):
    ask = lambda system, user, schema: {"holding": [], "steps": [{"action": a, "times": 1} for a in ("gesture", "kick")]}  # noqa: E731
    steps = D.read_request("he nods, then a high roundhouse kick with the left foot", "humanoid", ask=ask)
    assert [s.words for s in steps] == ["he nods", "a high roundhouse kick with the left foot"]
    taught = {"humanoid": {"gesture": {"A person nods.": None, "A person claps.": None}, "kick": {k: 0.9 for k in KICKS}}}
    said.phrase(steps, "humanoid", taught, by_words)
    assert (steps[1].sentence, steps[1].ruled) == (KICKS[2], True)
    low = [D.Step("kick", words=steps[1].words)]
    said.phrase(low, "humanoid", {"humanoid": {"kick": {k: 0.1 for k in KICKS}}}, by_words)
    assert low[0].sentence and low[0].ruled is False                                 # the rule fails its real recordings


def offered(monkeypatch, step, verdict):
    spec, asked = make_rig("humanoid", "L2", seed=1), []
    monkeypatch.setattr(D, "recipes_holding", lambda *a: [])
    monkeypatch.setattr(A, "score", lambda spec, family, action, clip: verdict(asked[-1]))
    sample = lambda spec, sentence, seed: asked.append(sentence) or MotionClip.rest(spec, frames=60)  # noqa: E731
    return D.candidates(spec, step, references={}, rng=np.random.default_rng(0), on_rig={}, sample=sample, captured=False), asked


def test_a_plain_sentence_that_was_taken_off_the_list_gives_way_to_the_closest_one_left():
    lie = lambda taught: said.phrase(steps := [D.Step("lie", words="he falls asleep")], "humanoid", {"humanoid": {"lie": dict.fromkeys(taught)}}, by_words) or steps[0].sentence      # noqa: E731
    assert lie(["A person lies down on the back."]) == "A person lies down on the back."
    assert not lie(["A person lies asleep.", "A person lies down on the back."])      # still offered: it is asked itself


def test_a_clip_no_rule_can_read_is_offered_and_marked_unchecked(monkeypatch):
    found, _ = offered(monkeypatch, D.Step("throw"), lambda sentence: {"rule": None, "pass": None})
    assert len(found) == 1 and found[0].how["checked"] is False and found[0].penalty == D.UNCHECKED_PENALTY


def test_the_plain_sentence_is_asked_where_the_closer_one_makes_nothing(monkeypatch):
    plain = D.known_sentence("humanoid", "kick")
    found, asked = offered(monkeypatch, D.Step("kick", sentence=KICKS[1]), lambda sentence: {"rule": "x", "pass": sentence == plain})
    assert set(asked) == {KICKS[1], plain} and found[0].how["sentence"] == plain and found[0].how["way_shown"] is False
    found, asked = offered(monkeypatch, D.Step("kick", sentence=KICKS[1]), lambda sentence: {"rule": "x", "pass": True})
    assert set(asked) == {KICKS[1]} and found[0].how["way_shown"] == "asked" and found[0].penalty == pytest.approx(0.1)


def test_a_sentence_whose_real_recordings_fail_the_rule_is_not_held_to_it(monkeypatch):
    found, _ = offered(monkeypatch, D.Step("hit_react", sentence="A person staggers forward and catches the balance.", ruled=False),
                       lambda sentence: {"rule": "hit-v1", "pass": False})
    assert found[0].how["checked"] is False and found[0].how["sentence"].startswith("A person staggers")
    assert offered(monkeypatch, D.Step("hit_react"), lambda sentence: {"rule": "hit-v1", "pass": False})[0] == []


def test_the_list_of_a_bundle_holds_what_was_taught_often_enough(tmp_path, monkeypatch):
    clip = lambda caption, split="train", action="gesture": {"family": "humanoid", "action": action, "caption": caption, "split": split, "skeleton": 0, "file": "x"}  # noqa: E731
    clips = [clip("A person nods.")] * 20 + [clip("A person claps.")] * 3 + [clip("A person salutes.", "val")] * 20 + [clip("A person nods, turning left.")] * 20
    (tmp_path / "index.json").write_text(json.dumps({"clips": clips, "skeletons": [{"file": "s"}]}), encoding="utf-8")
    from concurrent import futures

    class Here:
        def __init__(self, workers): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def map(self, f, jobs, chunksize): return map(f, jobs)
    monkeypatch.setattr(futures, "ProcessPoolExecutor", Here)
    monkeypatch.setattr(said, "_passes", lambda job: (job[0], None))
    assert said.lessons(tmp_path) == {"humanoid": {"gesture": {"A person nods.": None}}}


def test_a_recording_of_the_very_sentence_comes_before_a_generic_one(monkeypatch):
    from forge_motion import manifest

    spec = make_rig("humanoid", "L2", seed=1)
    still = MotionClip.rest(spec, frames=60)
    rows = [{"file": str(k), "action": "gesture", "caption": c, "credit": "c", "licence": "l"} for k, c in enumerate(["A person gestures with a hand."] * 9 + ["A person nods."])]
    monkeypatch.setattr(D, "recipes_holding", lambda *a: [])
    monkeypatch.setattr(D, "captured_rows", lambda: rows)
    monkeypatch.setattr(D, "CAPTURED_ACTIONS", {"gesture"})
    monkeypatch.setattr(D, "score", lambda *a: {"rule": "x", "pass": False})                    # the rule cannot read it, and must not be asked
    monkeypatch.setattr(manifest, "_load_window", lambda path: (spec, still))
    monkeypatch.setattr(manifest, "retarget_window", lambda source, clip, target, by_leg: (still, None))
    offer = lambda **k: D.candidates(spec, D.Step("gesture", **k), references={}, rng=np.random.default_rng(0), on_rig={})  # noqa: E731
    nod, = offer(sentence="A person nods.", ruled=False)
    assert nod.how["caption"] == "A person nods." and nod.how["way_shown"] is True and nod.penalty == 0.0
    assert offer() == []


def test_a_style_nobody_taught_the_action_in_does_not_hide_what_was_asked():
    taught = {"humanoid": {"gesture": {"A person nods.": None, "A person claps.": None}, "punch": {"A person angrily throws a punch.": 1.0, "A person nods.": 1.0}}}
    nod = D.Step("gesture", words="the old man nods", style="old")
    said.phrase([nod], "humanoid", taught, by_words)
    assert (nod.style, nod.sentence) == ("neutral", "A person nods.")
    walk = D.Step("walk_forward", words="walk like an old man", style="old")
    said.phrase([walk], "humanoid", {"humanoid": {"walk_forward": {"A person walks forward with a limp.": 1.0}}}, by_words)
    assert (walk.style, walk.sentence) == ("old", "")                                # walks were taught in every style


def test_the_taught_sentences_are_a_second_opinion_on_the_action(monkeypatch):
    torch = pytest.importorskip("torch")
    from forge_motion import reader_small as R

    monkeypatch.setattr(R, "embed", lambda texts, where=None: np.stack([[float("sleep" in t), float("sleep" not in t)] for t in texts]).astype(np.float32))
    said._taught_vectors.cache_clear()
    head = torch.nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[0, 1:] = 1.0                                                     # alone, it always says "get_up"
    reader = R.SmallReader(head, ["humanoid"], ["get_up", "lie"], embedder=lambda texts: np.zeros((len(texts), 2), np.float32))
    assert reader.classify("humanoid", ["the baby sleeps"], advised=True)[0][0] == "get_up"          # no list: as it was
    reader.taught = {"humanoid": {"lie": {"A person lies asleep.": 1.0}, "get_up": {"A person gets up from the ground.": 1.0}}}
    assert reader.classify("humanoid", ["the baby sleeps"], advised=True)[0][0] == "lie"
    assert reader.classify("humanoid", ["the baby sleeps"])[0][0] == "get_up"                          # cutting a sentence is judged as before
    said._taught_vectors.cache_clear()
