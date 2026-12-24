"""Caption wordings for T2 (plan step A1): variety without changing what the clip measured."""
import re

import pytest

from text2model_forge.learn.curation import taxonomy as T
from text2model_forge.learn.curation import wording as W


def test_every_bank_phrase_inflects_and_uses_no_held_out_word():
    for bank in (*W.VERBS.values(), *W.FAMILY_BANK.values()):
        for phrase in bank:
            for form in (str, W._third, W._ing):
                text = W._inflect(phrase, form)
                assert "~" not in text and "  " not in text
            assert not W.HELD_OUT_WORDS & set(re.findall(r"[a-z]+", phrase))
    for names in W.SUBJECTS.values():
        assert not W.HELD_OUT_WORDS & {w for name in names for w in name.lower().split()}


@pytest.mark.parametrize(("base", "third", "ing"), [
    ("collapse and ~die", "collapses and dies", "collapsing and dying"), ("fly", "flies", "flying"), ("lie down", "lies down", "lying down"),
    ("go at a run", "goes at a run", "going at a run"), ("punch", "punches", "punching"), ("hop", "hops", "hopping"),
    ("take off", "takes off", "taking off"), ("strike", "strikes", "striking"), ("stay put", "stays put", "staying put"),
    ("snap at something", "snaps at something", "snapping at something"), ("whip its tail", "whips its tail", "whipping its tail")])
def test_inflection(base, third, ing):
    assert W._inflect(base, W._third) == third
    assert W._inflect(base, W._ing) == ing


def test_measured_words_survive_every_wording():
    caption = T.caption("humanoid", "walk_forward", speed="slowly", direction="forward", phrase="with hands on hips", turn_deg=90)
    texts = W.wordings(caption, "humanoid", "walk_forward", 40)
    assert len(texts) == len(set(texts)) == 40 and caption not in texts
    for text in texts:
        assert re.search(r"slow", text) and re.search(r"forward|ahead", text)
        assert "with hands on hips" in text and "turning left" in text


def test_subjects_and_sentence_forms_vary_for_creatures():
    texts = W.wordings("A four-legged animal trots forward.", "quadruped", "trot", 40)
    assert len(texts) == 40
    assert any("horse" in t for t in texts) and any("wolf" in t or "dog" in t for t in texts)
    assert any(t.startswith("Trot") for t in texts) and any(" is " in t for t in texts)


def test_a_caption_without_its_own_verb_is_left_alone():
    assert W.wordings("An ogre lumbers forward.", "humanoid", "walk_forward", 10) == []
    assert W.wordings("A person salutes.", "humanoid", "gesture", 10) == []
    assert W.wordings("A person walks in place.", "humanoid", "walk_in_place", 5) != []


def test_same_seed_same_wordings():
    args = ("A bird glides slowly forward.", "bird", "glide", 12)
    assert W.wordings(*args) == W.wordings(*args)
    assert W.wordings(*args) != W.wordings(*args, seed=1)


def test_keep_doing_never_doubles_its_ending():
    texts = [t for a in ("walk_forward", "trot", "fly_flap", "glide") for f in (("bird",) if a in ("fly_flap", "glide") else ("quadruped",))
             for t in W.wordings(T.caption(f, a, direction="forward"), f, a, 200)]
    assert any("keeps" in t for t in texts) and not any("keeping" in t.lower() for t in texts)


def test_recaption_changes_training_sentences_only():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources/training"))
    pytest.importorskip("numpy")
    from forge_motion.recaption import recaption
    from forge_motion.release import _name

    clip = {"caption": "A bird lands.", "family": "bird", "action": "land", "paraphrases": ["A bird touches down."], "file": "clip_a.npy",
            "persona_captions": [], "sampling_weight": 0.5}
    index = {"clips": [{**clip, "split": "train"}, {**clip, "split": "val"}], "skeletons": {"s": {"file": "skel_s.npz"}}, "release_cache": {"x": 1}}
    refused = {_name("The bird lands.")}
    new, report = recaption(index, Path("cache"), refused)
    train, val = new["clips"]
    assert val["paraphrases"] == clip["paraphrases"]                                # validation stays comparable
    assert train["paraphrases"][0] == "A bird touches down." and len(train["paraphrases"]) > 20
    assert not refused & {_name(t) for t in train["paraphrases"]}                   # no exam sentence trains
    assert train["caption"] == clip["caption"] and train["sampling_weight"] == 0.5
    assert Path(train["file"]).is_absolute() and Path(new["skeletons"]["s"]["file"]).is_absolute()
    assert new["release_cache"] == index["release_cache"] and report["sentences after"] > report["sentences before"]


def test_wording_exam_refuses_a_sentence_training_saw():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources/training"))
    from forge_motion.exam_wording import summarise, wording_cases
    from forge_motion.release import _name

    exam = {"rigs": [{"id": "b", "family": "bird"}], "prompts": {"bird": {"land": "A bird lands."}}}
    wording = {"dev": {"bird": {"land": ["The gull comes down."]}}}
    cases = wording_cases(exam, wording, "dev", {_name("A bird lands.")})
    assert [c["kind"] for c in cases] == ["frozen", "fresh"]
    with pytest.raises(ValueError, match="already use"):
        wording_cases(exam, wording, "dev", {_name("The gull comes down.")})
    rows = [{**cases[0], "passes": 3}, {**cases[1], "passes": 1}]
    assert summarise(rows, 3)["kind"] == {"frozen": {"passed": 1, "sentences": 1}, "fresh": {"passed": 0, "sentences": 1}}
