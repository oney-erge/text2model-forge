"""The held-item finder (21 December) on a drawn figure with a blade in its hand, with stand-ins for its two models: what it carries from
pictures back to the surface, and what it refuses to be sure of."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "adapters"))

import held_item_finder as F  # noqa: E402

from text2model_forge.articulation import welds  # noqa: E402


@pytest.fixture(scope="module")
def figure(tmp_path_factory):
    """A slab of a body and a thin blade beside it, as one glTF mesh (y up): its path, and which vertices are the blade."""
    body = trimesh.creation.box((0.5, 1.8, 0.3)).subdivide().subdivide().subdivide().subdivide()       # a blade is a small share of it
    blade = trimesh.creation.box((0.06, 0.9, 0.03)).subdivide().subdivide().subdivide()
    blade.apply_translation((-0.45, 0.4, 0.1))
    mesh = trimesh.util.concatenate([body, blade])
    path = tmp_path_factory.mktemp("figure") / "figure.glb"
    mesh.export(path)
    vertices, faces, sample = F.surface(path)
    return path, vertices, faces, sample, vertices[:, 0] < -0.4


def models(figure, *, boxed=range(F.VIEWS), wrong=(), blind=False, named=None, asked=None):
    """A picture model and a segmenter that see the blade where it is drawn. ``boxed``: the first views it is boxed in; ``wrong``: first
    views whose mask is the body; ``blind``: every second look marks the body; ``named``: the only word it knows the blade by."""
    _, vertices, faces, sample, blade = figure
    points = sample(200_000)[0]
    centre, scale = F.frame(points)
    views, places = {}, {}

    def ask(picture, item):
        k = views.setdefault(picture.tobytes(), len(views))
        if asked is not None:
            asked.append(item)
        if named is not None and item != named:
            return None
        u, v, _ = F.project(points[points[:, 0] < -0.4], 2 * np.pi * k / F.VIEWS, 0.0, centre, scale)
        box = [1000 * u.min(), 1000 * v.min(), 1000 * u.max(), 1000 * v.max()]
        places[round(sum(box), 3)] = k
        return box if k in boxed else None

    def mask(picture, box):
        size = picture.shape[0]
        out = np.zeros((size, size), bool)
        x1, y1, x2, y2 = (int(np.clip(v, 0, size - 1)) for v in box)
        ink = (picture != 245).any(axis=2)
        out[y1:y2 + 1, x1:x2 + 1] = ink[y1:y2 + 1, x1:x2 + 1]
        first = size == F.SIZE
        k = places.get(round(sum(1000 * v / size for v in box), 3))
        return ink & ~out if (first and k in wrong) or (not first and blind) else out

    return ask, mask


def test_a_view_sees_the_front_surface_and_not_the_one_behind_it() -> None:
    rng = np.random.default_rng(0)
    wall = np.column_stack([rng.random(40_000), np.zeros(40_000), rng.random(40_000)])
    front, behind = wall - [0, 0.5, 0], wall
    centre, scale = F.frame(np.concatenate([front, behind]))
    vertices = np.concatenate([front[:200], behind[:200]])
    seen = F.seen_at(vertices, np.concatenate([front, behind]), 0.0, 0.0, centre, scale, 256)[2]           # azimuth 0 looks from -y
    from_behind = F.seen_at(vertices, np.concatenate([front, behind]), np.pi, 0.0, centre, scale, 256)[2]
    assert seen[:200].all() and seen[200:].mean() < 0.05 and from_behind[200:].all() and from_behind[:200].mean() < 0.05


def test_the_blade_is_carried_back_whole_and_the_body_left(figure) -> None:
    _, vertices, faces, sample, blade = figure
    labels, report = F.find(vertices, faces, sample, ["longsword"], *models(figure), log=lambda _: None)
    assert report["longsword"]["verdict"] == "found" and report["longsword"]["views_with_a_box"] == 8 and report["longsword"]["looks_that_agreed"] >= 8
    assert (labels[blade] == 1).mean() > 0.95 and (labels[~blade] == 1).mean() < 0.05


def test_two_wrong_masks_among_eight_do_not_carry_the_body_away(figure) -> None:
    _, vertices, faces, sample, blade = figure
    labels, report = F.find(vertices, faces, sample, ["longsword"], *models(figure, wrong=(2,)), log=lambda _: None)
    assert (labels[blade] == 1).mean() > 0.95 and (labels[~blade] == 1).mean() < 0.05, report


def test_nothing_boxed_is_nothing_held_and_little_seen_is_not_sure_and_neither_is_labelled(figure) -> None:
    _, vertices, faces, sample, _ = figure
    for options, answer in ((dict(boxed=()), "nothing held"), (dict(boxed=(0, 4)), "not sure"), (dict(blind=True), "not sure")):
        labels, report = F.find(vertices, faces, sample, ["longsword"], *models(figure, **options), log=lambda _: None)
        assert report["longsword"]["verdict"] == answer and not labels.any(), (options, report)
        assert report["longsword"]["looks_that_agreed"] == 0 or "blind" not in options            # a look that marks something else has no vote


@pytest.mark.parametrize(("seen", "answer"), [
    ((8, 12, 0.95, 0.05), "found"), ((3, 4, 0.70, 0.35), "found"), ((0, 0, 0.0, 0.0), "nothing held"),
    ((2, 12, 0.95, 0.05), "not sure"), ((8, 3, 0.95, 0.05), "not sure"), ((8, 12, 0.69, 0.05), "not sure"), ((8, 12, 0.95, 0.45), "not sure"),
])
def test_the_verdict_is_the_rule_written_before_the_test_characters_were_made(seen, answer) -> None:
    assert F.verdict(*seen) == answer


def test_a_box_is_read_from_the_models_words() -> None:
    assert F.first_box('```json\n[{"bbox_2d": [255, 43.5, 305, 415], "label": "sword"}]\n```') == [255.0, 43.5, 305.0, 415.0]
    assert F.first_box("[]") is None and F.first_box("I see no sword.") is None and F.first_box("[300, 40, 200, 90]") is None


def test_the_files_are_what_the_rig_reads(figure, tmp_path, monkeypatch) -> None:
    path, vertices, _, _, blade = figure
    ask, mask = models(figure)
    monkeypatch.setattr(F, "boxer", lambda *a, **k: ask)
    monkeypatch.setattr(F, "masker", lambda *a, **k: mask)
    monkeypatch.setattr(F, "lister", lambda *a, **k: lambda pictures: ["sword"])                      # the longsword, in the model's rough words
    assert F.main(["--mesh", str(path), "--items", "longsword", "--weights", str(tmp_path), "--output-directory", str(tmp_path / "out")]) == 0
    found = welds.read_found(tmp_path / "out/held_items.npz")
    assert found["names"] == ["longsword"] and (found["labels"][blade] == 1).mean() > 0.95 and np.ptp(found["points"][:, 2]) == pytest.approx(1.8, abs=0.01)
    assert json.loads((tmp_path / "out/held_items.json").read_text(encoding="utf-8"))["items"]["longsword"]["verdict"] == "found"


@pytest.mark.parametrize(("items", "seen", "more"), [
    (["tall tower shield"], ["staff", "shield"], ["staff"]),                 # the king's scepter, which nobody asked for
    (["dagger"], ["sword"], []), (["mace", "kite shield"], ["axe", "shield"], []), (["longbow"], ["bow"], []),
    (["sword"], [], []), ([], ["sword", "shield"], ["sword", "shield"]), (["sword"], ["sword", "sword"], []), (["crossbow"], ["bow"], [])])
def test_what_the_brief_does_not_account_for_is_looked_for_too(items, seen, more) -> None:
    assert F.unnamed(items, seen) == more


def test_a_thing_nobody_named_is_marked_when_it_is_found_and_only_told_when_it_is_not(figure, tmp_path, monkeypatch) -> None:
    """23 December: a king asked for with a shield came with a scepter, which stayed part of his arm and bent."""
    path, _, _, _, blade = figure
    pictures: list = []
    monkeypatch.setattr(F, "lister", lambda *a, **k: lambda shown: pictures.append(shown) or ["shield", "staff"])

    def run(name: str, *args: str, knows: str) -> tuple[dict, dict]:
        ask, mask = models(figure, named=knows)
        monkeypatch.setattr(F, "boxer", lambda *a, **k: ask)
        monkeypatch.setattr(F, "masker", lambda *a, **k: mask)
        assert F.main(["--mesh", str(path), "--weights", str(tmp_path), "--output-directory", str(tmp_path / name), *args]) == 0
        return json.loads((tmp_path / name / "held_items.json").read_text(encoding="utf-8")), welds.read_found(tmp_path / name / "held_items.npz")

    said, found = run("extra", "--items", "round shield", knows="staff")
    assert said["not_in_the_brief"] == ["staff"] and said["items"]["staff"]["verdict"] == "found"
    assert said["items"]["round shield"]["verdict"] == "nothing held" and (found["labels"][blade] == 2).mean() > 0.95
    assert len(pictures[0]) == 2 and pictures[0][0].shape == (F.SIZE, F.SIZE, 3) and (pictures[0][0] != pictures[0][1]).any()
    said, found = run("told", "--items", "round shield", knows="shield")
    assert list(said["items"]) == ["round shield"] and said["seen_but_not_marked"]["staff"]["verdict"] == "nothing held"      # no reason to guess
    said, _ = run("nobody", knows="staff")                                                             # no brief at all: whatever it sees
    assert list(said["items"]) == ["staff"] and list(said["seen_but_not_marked"]) == ["shield"]
    before = len(pictures)
    said, _ = run("named", "--items", "round shield", "--only-named", knows="staff")
    assert len(pictures) == before and list(said["items"]) == ["round shield"] and said["not_in_the_brief"] == []
    with pytest.raises(SystemExit):
        F.main(["--mesh", str(path), "--weights", str(tmp_path), "--output-directory", str(tmp_path / "none"), "--only-named"])


@pytest.mark.parametrize(("answer", "names"), [
    ('{"held": [{"object": " Sword ", "where": "right hand"}, {"object": "", "where": "left hand"}]}', ["sword"]), ('{"held": []}', []), ("no JSON", [])])
def test_the_list_is_read_from_the_models_words(monkeypatch, answer, names) -> None:
    import io

    sent: list = []

    def urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"message": {"content": answer}}).encode())

    monkeypatch.setattr(F.urllib.request, "urlopen", urlopen)
    assert F.lister("http://127.0.0.1:1", "model")([np.zeros((8, 8, 3), np.uint8)] * 2) == names
    assert len(sent[0]["messages"][0]["images"]) == 2 and sent[0]["format"] == F.HELD_SCHEMA


def test_the_other_half_is_found_when_the_segmenter_is_asked_for_the_whole_thing(figure) -> None:
    # 23 December: two of three shields came out by half, because a box round the found half cannot reach the rest.
    _, vertices, faces, sample, blade = figure
    ask, plain = models(figure)
    points = sample(600_000)[0]
    middle, wide = F.frame(points)
    top = float(np.median(vertices[blade][:, 2]))

    def half(picture, box):                                               # every mask stops at the blade's middle
        out = plain(picture, box)
        size = picture.shape[0]
        centre, scale = F.frame(sample(200_000)[0]) if size == F.SIZE else (middle, wide)
        cut = int(F.project(np.array([[0.0, 0.0, top]]), 0.0, 0.0, centre, scale)[1][0] * size)
        out[cut:] = False
        return out

    share = lambda mask: (F.find(vertices, faces, sample, ["longsword"], ask, mask, log=lambda _: None)[0][blade] == 1).mean()      # noqa: E731
    assert share(half) < 0.7

    def whole(picture, spots):
        size = picture.shape[0]
        ink = (picture != 245).any(axis=2)
        x, y = np.array(spots).T.astype(int)
        far = np.ones((size, size), bool)
        far[:, max(0, x.min() - 60):x.max() + 60] = False
        return [(ink & ~far, 0.95), (ink, 0.99), (ink & ~far, 0.5)]        # the thing, the whole figure (too large to be it), one it is not sure of

    def both(picture, box):
        x1, x2 = box[0], box[2]
        return plain(picture, [x1, 0, x2, picture.shape[0]]) if picture.shape[0] == F.LOOK_SIZE else half(picture, box)

    both.whole = whole
    labels, report = F.find(vertices, faces, sample, ["longsword"], ask, both, log=lambda _: None)
    assert (labels[blade] == 1).mean() > 0.9 and (labels[~blade] == 1).mean() < 0.05, report


def test_an_item_that_came_out_as_another_thing_is_asked_for_by_its_kind(figure) -> None:
    _, vertices, faces, sample, blade = figure
    asked: list[str] = []
    labels, report = F.find(vertices, faces, sample, ["spiked mace"], *models(figure, named="weapon", asked=asked), log=lambda _: None)
    assert asked == ["spiked mace"] * 8 + ["weapon"] * 8
    assert report["spiked mace"]["verdict"] == "found" and (labels[blade] == 1).mean() > 0.95
    asked.clear()
    F.find(vertices, faces, sample, ["spiked mace"], *models(figure, asked=asked), log=lambda _: None)
    assert asked == ["spiked mace"] * 8                                   # seen well enough: nobody asks twice
    assert F.kind_of("round wooden shield") == "shield"


@pytest.mark.parametrize(("codes", "answer"), [([], True), ([500], True), ([500, 500], False), ([404], False)])
def test_one_failed_answer_of_the_model_server_does_not_lose_the_character(monkeypatch, codes, answer) -> None:
    """23 December: the server answered 500 once in the middle of a character, and the finder gave the whole character up."""
    import io
    import urllib.error

    left = list(codes)

    def urlopen(request, timeout):
        if left:
            raise urllib.error.HTTPError(request.full_url, left.pop(0), "failed", {}, None)
        return io.BytesIO(b'{"message": {"content": "[{\\"bbox_2d\\": [10, 20, 300, 400]}]"}}')

    monkeypatch.setattr(F.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(F, "SERVER_REST_S", 0.0)
    ask = F.boxer("http://127.0.0.1:1", "model")
    if answer:
        assert ask(np.zeros((8, 8, 3), np.uint8), "sword") == [10.0, 20.0, 300.0, 400.0]
    else:
        with pytest.raises(urllib.error.HTTPError):
            ask(np.zeros((8, 8, 3), np.uint8), "sword")


def test_all_that_the_finder_imports_is_installed_with_the_motion_extra() -> None:
    """23 December: scipy was in nobody's list, so on a fresh install the finder failed and the rig went back to the guess."""
    import ast
    import tomllib

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    listed = {re.split(r"[<>=~ \[]", name)[0].lower() for name in [*project["dependencies"], *project["optional-dependencies"]["motion"]]}
    tree = ast.parse((root / "resources/adapters/held_item_finder.py").read_text(encoding="utf-8"))
    used = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    used |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    outside = {{"PIL": "pillow"}.get(name, name) for name in used - set(sys.stdlib_module_names)}
    assert outside and outside <= listed, outside - listed
