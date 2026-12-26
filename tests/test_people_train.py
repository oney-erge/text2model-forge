"""The training of the people's model (forge_motion/people_train.py): the mirror, the draw of lessons, stopping and going on."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

torch = pytest.importorskip("torch")

from forge_motion import people as P  # noqa: E402
from forge_motion import people_train as T  # noqa: E402
from tests.test_people_model import a_turning_walk, one_body  # noqa: E402

SAID = ["A person turns left.", "A person turns right.", "A person walks."]


def test_the_mirror_of_a_recording_is_the_recording_of_the_mirror():
    body = P.Body(one_body())
    even = np.array(body.bones)
    for part in {part[:-2] for part in body.parts if part and part[-2:] == "_l"}:                    # the drawn body is not quite even
        left, right = body.parts.index(f"{part}_l"), body.parts.index(f"{part}_r")
        even[right] = even[left] * [-1, 1, 1]
    even[[n for n, part in enumerate(body.parts) if not part or part[-2:] not in ("_l", "_r")], 0] = 0
    body.bones = even
    turns, roots = a_turning_walk(body)
    left, right = body.parts.index("calf_l"), body.parts.index("calf_r")
    other = turns.copy()
    other[:, [left, right]] = turns[:, [right, left]]
    other[..., 1:3] *= -1                                                                            # a turn seen in the mirror of x
    order, sign = T.mirror(body)
    seen = torch.from_numpy(body.frames(turns, roots))[:, order] * sign
    assert np.allclose(seen.numpy(), body.frames(other, roots * [-1, 1, 1]), atol=2e-3)
    assert torch.equal(order[order], torch.arange(body.channels))


@pytest.fixture
def prepared(tmp_path):
    """Two recordings: a walk that curves to the left, and the same frames numbered by their row in the first value."""
    body = P.Body(one_body())
    walk = body.frames(*a_turning_walk(body))
    counted = walk.copy()
    counted[:, 0] = np.arange(150, 300)
    np.save(tmp_path / "frames-0.npy", walk)
    np.save(tmp_path / "frames-1.npy", counted)
    (tmp_path / "lessons.json").write_text(json.dumps([[0, "turn", [SAID[0]], "one"], [10, "turn", [SAID[0]], "one"], [160, "walk", [SAID[2]], "two"]]))
    (tmp_path / "shares.json").write_text(json.dumps({"turn": 1, "walk": 3}))
    (tmp_path / "vocab.json").write_text(json.dumps({"7": 1}))
    rng = np.random.default_rng(0)
    tokens = np.zeros((3, 77), int)
    tokens[:, 1] = 7
    np.savez(tmp_path / "text.npz", texts=np.array(SAID), states=rng.normal(size=(3, P.WORDS, 512)).astype(np.float16), tokens=tokens, lengths=np.array([5, 5, 4]))
    np.save(tmp_path / "mean.npy", np.zeros(body.channels, np.float32))
    np.save(tmp_path / "std.npy", np.ones(body.channels, np.float32))
    return body, tmp_path


def test_lessons_are_drawn_by_their_share_and_turned_with_their_words(prepared):
    body, cache = prepared
    lessons = T.Lessons(cache, body, "cpu")
    torch.manual_seed(1)
    frames, words, mask = lessons.draw(4000)
    assert frames.shape == (4000, P.FRAMES, body.channels) and words.shape == (4000, P.WORDS, 513)
    of = [(words == lessons.words[n]).all((1, 2)) for n in range(3)]
    assert of[2].float().mean() == pytest.approx(0.75, abs=0.04)                                     # one lesson of three, three shares of four
    assert of[0].float().mean() == pytest.approx(0.125, abs=0.03) and of[1].float().mean() == pytest.approx(0.125, abs=0.03)
    assert (frames[of[0], 60, 3] > 0.3).all() and (frames[of[1], 60, 3] < -0.3).all()                # "right" is said of a clip that turns right
    walk = frames[of[2]]
    assert (walk[:, 0, 0].abs() == 160).all() and (walk[:, -1, 0].abs() == 279).all()                # the rows of the second file, in order
    assert mask[of[2]].sum(1).unique().tolist() == [4]


def test_a_source_can_be_kept_out_and_a_broken_folder_is_refused(prepared):
    body, cache = prepared
    assert T.Lessons(cache, body, "cpu", {"two"}).size == 2
    with pytest.raises(ValueError, match="no lessons"):
        T.Lessons(cache, body, "cpu", {"one", "two"})
    rows = json.loads((cache / "lessons.json").read_text())
    (cache / "lessons.json").write_text(json.dumps([*rows, [200, "walk", [SAID[2]], "two"]]))
    with pytest.raises(ValueError, match="past the end"):
        T.Lessons(cache, body, "cpu")
    (cache / "lessons.json").write_text(json.dumps([*rows, [0, "walk", ["Nobody wrote this."], "two"]]))
    with pytest.raises(ValueError, match="Nobody wrote this"):
        T.Lessons(cache, body, "cpu")


def test_the_rate_is_level_and_then_goes_down():
    assert T.rate(0, 30000, 1.0) == pytest.approx(0.001)
    assert T.rate(5000, 30000, 1.0) == T.rate(17900, 30000, 1.0) == 1.0
    assert T.rate(24000, 30000, 1.0) == pytest.approx(0.525, abs=0.001)
    assert T.rate(30000, 30000, 1.0) == pytest.approx(0.05)


def test_a_run_stops_at_the_pause_file_and_goes_on_where_it_was(prepared, tmp_path, capsys):
    body, cache = prepared
    how = {"size": {"dim": 32, "depth": 1, "heads": 2}, "batch": 8, "device": "cpu"}
    run = tmp_path / "run"
    run.mkdir()
    (run / "PAUSE").touch()
    assert T.train(cache, run, body, until=80, **how) == 50
    (run / "PAUSE").unlink()
    paused = torch.load(run / "last.pt", weights_only=True)
    assert paused["step"] == 50 and not (run / "saving.pt").exists()
    assert T.train(cache, run, body, until=80, resume=True, **how) == 80
    assert "from step 50" in capsys.readouterr().out
    done = torch.load(run / "last.pt", weights_only=True)
    assert done["step"] == 80 and not torch.equal(done["net"]["inp.weight"], paused["net"]["inp.weight"])
    made = P.People.of_run(run / "ema-000080.pt", cache, body.spec, {"walk": {SAID[2]: 1.0}})                     # what `people` puts into a bundle
    assert made.net.d == 32 and made.table == {7: 1}
