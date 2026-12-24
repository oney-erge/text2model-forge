"""A body that stands on four legs, measured and moved on bodies made of capsules."""

from __future__ import annotations

import json
import re
from math import cos, pi, radians, sin
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree
from test_program_sprites import FAKE
from test_sculpted_fighter import Pose, person, silhouette, skin

from text2model_forge.articulation.volume_weights import voxelize
from text2model_forge.asset_language import biped, bodies, combat, embody, footfall, reviewing, sculpting, spriting
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.asset_language.timing import _accessor, _unpack_glb
from text2model_forge.settings import resolve_settings

WORDS = """asset 1 hound "Grey hound"
kit armour
stands on four legs
part body skin - - plate #6F6A62
sculpt body 1.0 "A grey hound" seed 3
part head skin body neck visor #6F6A62
"""
FORE, HIND, OUT = 0.27, -0.28, 0.11  # where its legs stand, in metres from its middle
EXAMPLES = Path(__file__).parents[1] / "examples" / "asset-language"


def beast(*, head="up", tail=0.035, fur=False, fused=False, trailing=False, turn=0.0, aside=None):
    """One surface on four legs, about a metre high, facing +Z before it is turned. Its joints are known. `aside` is how many
    degrees its neck and its head are turned to its left."""
    limbs = [((0, 0.60, -0.30), (0, 0.62, 0.30), 0.15)]
    if aside:
        neck, look = ((sin(radians(angle)), cos(radians(angle))) for angle in aside)
        top = (0.20 * neck[0], 0.36 + 0.20 * neck[1])
        limbs += [((0, 0.66, 0.36), (top[0], 0.85, top[1]), 0.085), ((top[0], 0.86, top[1]), (top[0] + 0.18 * look[0], 0.84, top[1] + 0.18 * look[1]), 0.08)]
    elif head == "up":
        limbs += [((0, 0.66, 0.36), (0, 0.84, 0.54), 0.085), ((0, 0.86, 0.56), (0, 0.84, 0.74), 0.08)]
        limbs += [((0.05 * s, 0.93, 0.56), (0.06 * s, 0.99, 0.55), 0.025) for s in (-1, 1)]
    else:
        limbs += [((0, 0.60, 0.38), (0, 0.48, 0.58), 0.085), ((0, 0.46, 0.60), (0, 0.38, 0.76), 0.08)]
    if trailing:
        limbs.append(((0, 0.60, -0.42), (0, 0.03, -0.72), 0.035))
    elif tail:
        limbs.append(((0, 0.66, -0.42), (0, 0.50, -0.80), tail))
    for s in (-1, 1):
        limbs += [((OUT * s, 0.52, FORE), (OUT * s, 0.05, FORE), 0.05), ((OUT * s, 0.04, FORE), (OUT * s, 0.04, FORE + 0.06), 0.045),
                  ((OUT * s, 0.52, HIND + 0.01), (OUT * s, 0.05, HIND - 0.01), 0.055), ((OUT * s, 0.04, HIND - 0.01), (OUT * s, 0.04, HIND + 0.05), 0.045)]
    if fused:
        limbs.append(((0, 0.03, HIND), (0, 0.5, HIND), 0.1))
    if fur:
        # Tufts all over the trunk, the neck and the tail, some of them hanging under the belly.
        rng = np.random.default_rng(7)
        for a, b, r in limbs[:4]:
            for t, angle in zip(rng.uniform(0, 1, 40), rng.uniform(0, 2 * pi, 40)):
                at = np.add(a, t * np.subtract(b, a)) + (r * np.cos(angle), r * np.sin(angle), 0)
                limbs.append((at, at + (0.03 * np.cos(angle), 0.03 * np.sin(angle), -0.02), 0.022))
    mesh = skin(limbs, (-0.4, -0.06, -1.0), (40, 58, 100))
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    mesh.vertices = mesh.vertices @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    return mesh


def measured(mesh, hints=None):
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    return bodies.measure(v, f, float(np.ptp(v[:, 1])), 4, hints)


def program(*phases, extra=""):
    lines = [f'phase p{i} {action} {target} {seconds} 1 "{action}"' for i, (action, target, seconds) in enumerate(phases)]
    return parse(WORDS + extra + "\n".join(lines) + "\n")


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    root = tmp_path_factory.mktemp("beast")
    (root / "body").mkdir()
    mesh = beast()
    mesh.export(root / "body" / "mesh.glb")
    silhouette(mesh, (120, 110, 100)).save(root / "body" / "front.png")
    return root


def test_the_legs_the_head_and_the_tail_come_from_the_shape():
    vertices, body, turn = measured(beast())
    assert abs(turn) < 3 and len(body.limbs) == 4
    for pair, far in (("fore", FORE), ("hind", HIND)):
        for side, s in bodies.SIDES:
            limb = body.limb(pair, side)
            assert np.allclose(limb.ankle, (s * OUT, 0.06, far + 0.005), atol=0.03)
            # The leg turns inside the trunk, above where it leaves it, and stands a little bent the way it will fold.
            assert limb.root[1] > 0.5 and abs(limb.root[2] - far) < 0.04
            bent = limb.knee[2] - (limb.root[2] + limb.ankle[2]) / 2
            assert bent * bodies.BEND[pair] > 0.01
    # The head end is followed through the neck, so the head is above and ahead of the shoulders, and the nose is its far end.
    assert body.shoulder[2] < body.neck[2] < body.head[2] < body.nose[2] and body.head[1] > body.shoulder[1] + 0.1
    assert body.nose[2] == pytest.approx(0.8, abs=0.05)
    # The tail begins behind the hips, where the body has thinned, and ends at its tip.
    assert len(body.tail) == 3 and body.tail[0][2] < body.hip[2] and body.tail[-1][2] == pytest.approx(-0.8, abs=0.06)
    # The body stands on the floor with its middle between its legs.
    assert vertices[:, 1].min() == pytest.approx(0, abs=1e-6) and abs(vertices[:, 0].min() + vertices[:, 0].max()) < 0.03


def test_the_model_may_stand_any_way():
    straight = measured(beast())[1]
    # A model that lies across faces neither way, so the shape alone says where the head is.
    vertices, across, turn = measured(beast(turn=90))
    assert abs(abs(turn) - 90) < 3 and vertices[:, 2].max() == pytest.approx(0.82, abs=0.06)
    for a, b in zip(straight.limbs, across.limbs):
        assert a.name == b.name and np.allclose(a.ankle, b.ankle, atol=0.03) and np.allclose(a.root, b.root, atol=0.04)
    assert measured(beast(turn=90), {"head": (0, 0.85, 0.6)})[0][:, 2].max() == pytest.approx(0.82, abs=0.06)
    # One that faces backwards disagrees with its own shape. That is refused, and the message writes out the line that
    # settles it for either end, with the head where it was measured.
    with pytest.raises(ValueError, match="cannot tell its head from its tail") as refused:
        measured(beast(turn=180))
    lines = re.findall(r"landmark body head (\S+) (\S+) (\S+) if it is ([a-z ]+)", str(refused.value))
    assert [where for *_, where in lines] == ["where the model faces", "at the other end"]
    hint = tuple(float(x) for x in lines[1][:3])
    vertices, about, turn = measured(beast(turn=180), {"head": hint})
    assert hint[2] < 0 and abs(abs(turn) - 180) < 3 and vertices[:, 2].max() == pytest.approx(0.82, abs=0.06)
    assert about.nose[2] > about.head[2] > about.shoulder[2] > about.hip[2] and np.allclose(about.head, straight.head, atol=0.03)


@pytest.mark.parametrize("shape", [dict(fur=True), dict(head="down"), dict(tail=0.075), dict(tail=0)])
def test_fur_a_lowered_head_a_thick_tail_and_no_tail_are_still_measured(shape):
    _, body, _ = measured(beast(**shape))
    for pair, far in (("fore", FORE), ("hind", HIND)):
        assert np.allclose(body.limb(pair, "left").ankle, (OUT, 0.06, far + 0.005), atol=0.035)
    assert body.nose[2] > body.head[2] > body.shoulder[2]
    if shape.get("head") == "down":
        assert body.nose[1] < body.shoulder[1]
    assert bool(body.tail) == (shape.get("tail") != 0)


def test_a_tail_heavier_than_the_head_needs_a_word_from_the_program():
    heavy = beast(head="down", tail=0.11)
    with pytest.raises(ValueError, match="cannot tell its head from its tail") as refused:
        measured(heavy)
    hint = tuple(float(x) for x in re.search(r"landmark body head (\S+) (\S+) (\S+) if it is where the model faces", str(refused.value)).groups())
    _, body, _ = measured(heavy, {"head": hint})
    assert hint[2] > 0 and body.nose[2] > body.head[2] > body.shoulder[2] and body.nose[1] < body.shoulder[1]
    assert np.allclose(body.head, np.multiply(hint, body.height))


def test_a_body_that_cannot_be_measured_is_refused():
    with pytest.raises(ValueError, match="only three of its legs stand apart on the ground and it needs four"):
        measured(beast(fused=True))
    with pytest.raises(ValueError, match="more than four things stand on the ground"):
        measured(beast(trailing=True))
    with pytest.raises(ValueError, match="only two of its legs stand apart"):
        measured(person())
    with pytest.raises(ValueError, match="unknown landmarks: wrist; a body on four legs has hip, shoulder, neck, head, tail"):
        measured(beast(), {"wrist": (0, 0, 0)})


def test_landmarks_correct_what_was_measured():
    plain = measured(beast())[1]
    _, body, _ = measured(beast(), {"hip": (0.2, 0.6, -0.3), "neck": (0, 0.7, 0.4)})
    assert np.allclose(body.hip, (0.2 * plain.height, 0.6 * plain.height, -0.3 * plain.height)) and np.allclose(body.neck, (0, 0.7 * plain.height, 0.4 * plain.height))
    assert np.allclose(body.limb("hind", "right").root, (-body.hip[0], body.hip[1], body.hip[2])) and body.shoulder == plain.shoulder


def test_two_legs_and_four_legs_are_found_by_one_rule():
    # The limbs that carry a body are what stands apart on the ground. An upright fighter has two of them.
    mesh = person()
    grid = voxelize(np.asarray(mesh.vertices), np.asarray(mesh.faces), 128, close=1)
    columns = bodies._standing(grid["solid"], 2, 4, 2)
    out = sorted(float(np.mean([grid["origin"][0] + (np.argwhere(cells)[:, 0].mean() + 0.5) * grid["size"] for _, cells in column])) for column in columns)
    assert len(columns) == 2 and np.allclose(out, (-0.2, 0.2), atol=0.06)
    measured_up = embody.measure(np.asarray(mesh.vertices), np.asarray(mesh.faces), 1.8)[1]
    top = max(grid["origin"][1] + (column[-1][0] + 0.5) * grid["size"] for column in columns) - np.asarray(mesh.vertices)[:, 1].min()
    assert measured_up.ankle[1] < top < measured_up.hip + 0.1


def test_every_leg_steps_by_the_same_rule():
    # One pair is half a cycle apart. Every further pair steps a set share of a cycle after the one behind it.
    assert footfall.lags(1) == [(0.0, 0.5)]
    assert footfall.lags(2, 0.25) == [(0.0, 0.5), (0.75, 0.25)] and footfall.lags(2, 0.5) == [(0.0, 0.5), (0.5, 0.0)]
    # The rule gives what the kit's stride did before it was shared, to the last bit.
    for duty, stride, lift in ((0.36, 0.63, 0.26), (0.6, 0.4956, 0.126)):
        for p in np.linspace(0, 0.999, 211):
            if p < duty:
                old = (stride * (0.5 - p / duty), 0.0, None)
            else:
                t = (p - duty) / (1 - duty)
                old = (stride * (-0.5 + combat._smooth(t)), lift * sin(pi * t) ** 1.4, t)
            assert footfall.step(float(p), duty, stride, lift) == old

    def ramped(x):
        t = min(1.0, x / 0.5)
        return 0.5 * (t**3 - t**4 / 2) + max(0.0, x - 0.5)

    for u in np.linspace(0, 1, 41):
        phase = float(u) * 5
        old = 1.75 * ramped(phase) if phase <= 2.5 else 1.75 * (2 * ramped(2.5) - ramped(5 - phase))
        assert footfall.travel(1.75, float(u), 5) == old


def test_the_new_line_round_trips_and_old_programs_keep_their_revision():
    first = parse(WORDS + 'landmark body head 0 0.8 0.5\nphase bite swing head 0.8 1 "bite"\n')
    again = parse(expanded_source(first))
    assert first.stands == 4 and again == first and again.revision == first.revision
    # Two legs are what every program has had, so saying it changes nothing, and a program that does not say it has no such field.
    upright = WORDS.replace("stands on four legs\n", "")
    assert parse(upright.replace("kit armour\n", "kit armour\nstands on two legs\n")).revision == parse(upright).revision
    assert "stands" not in parse(upright).model_dump() and parse(upright).revision != first.revision
    assert parse('asset 1 old "An old one"\npart body skin - - plate #112233\n').revision == "54a6ee60a117cdd66f85348a4e514c8325002f06e65a7d1c06725f3b5df6890e"
    assert parse(upright).revision == "bdb2141532ae9c96660251a709c3e06831ea9b73d808421bf2bceedc33c409be"
    with pytest.raises(ValueError, match="expected stands on two or four legs"):
        parse(WORDS.replace("four legs", "six legs"))
    # Hands swing what they hold. Without hands the head strikes.
    with pytest.raises(ValueError, match="swing incompatible with head"):
        parse(upright + 'phase bite swing head 0.8 1 "bite"\n')


def test_it_is_drawn_once_from_its_side_and_an_upright_body_as_before():
    beast_program, upright = parse(WORDS), parse(WORDS.replace("stands on four legs\n", ""))
    words, _ = sculpting.prompt(beast_program, beast_program.parts[0], None, sculpting.drawn(beast_program, beast_program.parts[0]))
    assert sculpting.drawn(beast_program, beast_program.parts[0]) == ("front",) and sculpting.placed(beast_program, beast_program.parts[0])
    assert "One single grey hound alone, seen from its side" in words and "on all four legs" in words and "A-pose" not in words
    assert sculpting.views(beast_program, beast_program.parts[0], 60) == {"ahead": (0, 0.0), "behind": (180, 0.0)}
    # Its back is what a camera above it sees, and no drawing from the side shows it.
    seen = parse(WORDS + "camera 30 96 directions 8 outline 1\n")
    assert sculpting.views(seen, seen.parts[0], 60) == {"ahead": (0, 0.0), "behind": (180, 30.0)}
    assert sculpting.drawn(upright, upright.parts[0]) == ("front", "back") and not sculpting.placed(upright, upright.parts[0])
    assert sculpting.prompt(upright, upright.parts[0])[0] == (
        "Character turnaround sheet of the same grey hound shown twice at identical scale: on the left the straight front view, on the right the straight back view. "
        "Hand-painted game art with large simple shapes and a strong silhouette. A grey hound. Standing upright in a symmetrical relaxed A-pose, straight arms held well "
        "away from the body, both hands closed in tight fists holding nothing, legs apart. No weapon, no shield, no cape. Full body from head to feet visible in both views, "
        "generous margin. Soft even light, flat pure chroma-key green (#00ff00) background, no cast shadow, no text.")
    assert set(sculpting.views(upright, upright.parts[0], 60)) == {"left", "right"}
    # The reviewer is asked about what was asked for.
    assert "standing on its four legs" in reviewing.facts(beast_program, beast_program.parts[0], "body")[0]
    assert "once from the front and once from the back" in reviewing.facts(upright, upright.parts[0], "body")[0]


def test_what_a_body_on_four_legs_cannot_do_is_refused_in_plain_words(art):
    with pytest.raises(ValueError, match="no hands or shoulders for the kit's equipment; leave out weapon"):
        embody.preview(parse(WORDS + 'part weapon rigid_held body hand_right sword #E4EEF7\nsculpt weapon 1.2 "A sword"\n'), art)
    with pytest.raises(ValueError, match="a body on four legs can idle, walk, run, swing, hit, stagger, fall, not march"):
        embody.preview(program(("march", "body", 2.0)), art)
    with pytest.raises(ValueError, match="swing needs head"):
        embody.preview(program(("swing", "body", 0.8)), art)
    with pytest.raises(ValueError, match="unknown strike slash; use bite"):
        embody.preview(parse(WORDS + 'phase a swing head 0.8 1 "a"\nstrike a slash\n'), art)
    with pytest.raises(ValueError, match="the keys of poke place hands"):
        embody.preview(parse(WORDS + 'attack poke 0.45\nkey poke 0.25 right -0.5 -0.3 -0.3\nkey poke 0.6 right -0.1 -0.1 0.9\nphase a swing head 0.8 1 "a"\nstrike a poke\n'), art)
    with pytest.raises(ValueError, match="a trail is the streak a blade leaves; leave out the trail line"):
        embody.preview(parse(WORDS + "trail #FFFFFF\n"), art)
    with pytest.raises(ValueError, match="leave out the stance line"):
        embody.preview(parse(WORDS.replace("kit armour\n", "kit armour\nstance ready\n")), art)


def test_its_portrait_is_cut_from_the_drawing_that_shows_its_face(art, tmp_path, monkeypatch):
    run = subprocess.run
    monkeypatch.setattr(spriting.subprocess, "run", lambda command, **options: run([sys.executable, "-c", FAKE, command[-1]], **options))
    seen = parse(expanded_source(program(("idle", "body", 1.0))) + "portrait 64\ncamera 30 40\nsheet idle p0 2 4\n")
    model = embody.preview(seen, art)
    # The drawing its model was made from shows its flank, so without the other one there is no face to show.
    with pytest.raises(ValueError, match=r"ahead\.png is missing; draw the sides"):
        spriting.sprites(seen, *model, tmp_path / "blind", blender="blender", art=art)
    ahead = Image.new("RGBA", (100, 200))
    ahead.paste((180, 40, 40, 255), (30, 10, 70, 190))
    (tmp_path / "body").mkdir()
    ahead.save(tmp_path / "body" / "ahead.png")
    Image.new("RGBA", (100, 200), (40, 180, 40, 255)).save(tmp_path / "body" / "front.png")
    made = spriting.sprites(seen, *model, tmp_path / "made", blender="blender", art=tmp_path)
    face = np.asarray(Image.open(tmp_path / "made" / made["portrait"]))
    assert face.shape == (64, 64, 4) and tuple(face[30, 32]) == (180, 40, 40, 255)


def test_it_compiles_to_one_skinned_clip_that_walks_on_planted_feet(art):
    data, report = embody.preview(program(("idle", "body", 1.0), ("walk", "body", 4.0), ("run", "body", 2.0)), art)
    doc, blob = _unpack_glb(data)
    names = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    assert names[:5] == ["body", "hips", "chest", "neck", "head"] and {"tail", "tail_1", "hind_thigh_left", "fore_foot_right"} <= set(names) and len(names) == 19
    figure = next(m for m in doc["meshes"] if m["name"] == "figure")["primitives"][0]
    weights = _accessor(doc, blob, figure["attributes"]["WEIGHTS_0"], "VEC4")
    assert np.allclose(weights.sum(axis=1), 1, atol=1e-5) and report["binding"]["method"] == "volume-smooth" and report["stands"] == 4
    # Skin near each paw follows that leg's foot or shin.
    place = _accessor(doc, blob, figure["attributes"]["POSITION"], "VEC3")
    entry = doc["accessors"][figure["attributes"]["JOINTS_0"]]
    owner = np.frombuffer(blob, "<u2", 4 * entry["count"], doc["bufferViews"][entry["bufferView"]]["byteOffset"]).reshape(-1, 4)
    for pair, far in (("fore", FORE), ("hind", HIND)):
        for side, s in bodies.SIDES:
            paw = (s * place[:, 0] > 0.04) & (place[:, 1] < 0.08) & (np.abs(place[:, 2] - far) < 0.12)
            lead = owner[paw][np.arange(paw.sum()), weights[paw].argmax(axis=1)]
            assert paw.sum() > 20 and np.isin(lead, [names.index(f"{pair}_foot_{side}"), names.index(f"{pair}_shin_{side}")]).mean() > 0.95
    idle, walk, run = report["intervals"]
    assert (idle["end_z"], walk["start_z"]) == (0, 0) and walk["cycles"] >= 2 and run["end_z"] - run["start_z"] > walk["end_z"] - walk["start_z"] > 0.5
    clip = Pose(data)
    feet = [f"{pair}_foot_{side}" for pair in bodies.PAIRS for side in ("right", "left")]
    rest = {name: clip.world(name, 0)[:3, 3] for name in feet}
    # Standing still, every foot stays where it is while the body breathes.
    for frame in range(clip.at(0), clip.at(idle["end_s"]), 6):
        assert all(np.allclose(clip.world(name, frame)[:3, 3], rest[name], atol=2e-3) for name in feet)
    # In the middle of the walk the body is up to speed. A foot on the ground does not slide, and no foot goes under the ground.
    frames = range(clip.at(walk["start_s"] + 1.2), clip.at(walk["end_s"] - 1.2))
    track = {name: np.array([clip.world(name, frame)[:3, 3] for frame in frames]) for name in feet}
    down = {name: track[name][:, 1] < rest[name][1] + 1e-3 for name in feet}
    for name in feet:
        assert track[name][:, 1].min() > rest[name][1] - 2e-3 and track[name][:, 1].max() > rest[name][1] + 0.03
        still = np.abs(np.diff(track[name][:, 2]))[down[name][1:] & down[name][:-1]]
        assert len(still) > 20 and still.max() < 1e-3
    # Two feet are always down and mostly three, and they land one after another: hind right, fore right, hind left, fore left.
    assert np.sum(list(down.values()), axis=0).min() >= 2 and np.mean(np.sum(list(down.values()), axis=0) >= 3) > 0.7
    landed = {name: frames[int(np.flatnonzero(~down[name][:-1] & down[name][1:])[0]) + 1] for name in feet}
    order = sorted(feet, key=landed.get)
    start = order.index("hind_foot_right")
    assert [order[(start + n) % 4] for n in range(4)] == ["hind_foot_right", "fore_foot_right", "hind_foot_left", "fore_foot_left"]
    # At a run the legs that lie across from each other move together, and for a moment no foot is down.
    frames = range(clip.at(run["start_s"] + 0.7), clip.at(run["end_s"] - 0.7))
    high = {name: np.array([clip.world(name, frame)[1, 3] for frame in frames]) - rest[name][1] for name in feet}
    assert np.abs(high["hind_foot_right"] - high["fore_foot_left"]).max() < 2e-3 and np.abs(high["hind_foot_left"] - high["fore_foot_right"]).max() < 2e-3
    assert np.min([high[name] for name in feet], axis=0).max() > 0.01
    # The body joint is the root, over the middle of the feet, and it goes forward with the walk.
    body = np.array([clip.world("body", frame)[:3, 3] for frame in (0, clip.at(walk["end_s"]))])
    assert doc["nodes"][doc["skins"][0]["joints"][0]]["name"] == "body" and abs(body[0, 2]) < 1e-6 and body[1, 2] == pytest.approx(walk["end_z"], abs=1e-3)


@pytest.mark.parametrize("aside", [(0, 0.01), (15, 55), (-30, -80)])
def test_an_animal_drawn_looking_aside_looks_where_it_goes(aside, tmp_path):
    (tmp_path / "body").mkdir()
    mesh = beast(aside=aside)
    mesh.export(tmp_path / "body" / "mesh.glb")
    silhouette(mesh, (120, 110, 100)).save(tmp_path / "body" / "front.png")
    made = bodies.measure(np.asarray(mesh.vertices), np.asarray(mesh.faces), 1.0, 4)[0]
    data, report = embody.preview(program(("idle", "body", 1.0)), tmp_path)
    # How far it looked aside is measured. The joints of the neck and the head are in the middle, with the nose ahead of them.
    assert np.allclose(report["looked_aside"], aside, atol=14)
    head, nose = report["joints"]["head"], report["joints"]["nose"]
    assert head[1] < nose[1] and nose[1] == pytest.approx(0.82, abs=0.08)
    doc, blob = _unpack_glb(data)
    figure = next(m for m in doc["meshes"] if m["name"] == "figure")["primitives"][0]
    place = _accessor(doc, blob, figure["attributes"]["POSITION"], "VEC3")
    # The skin went with them: what is furthest ahead is the nose, in the middle, and nothing of the head is left at the side.
    tip = place[place[:, 2] > place[:, 2].max() - 0.05]
    assert place[:, 2].max() == pytest.approx(0.82, abs=0.08) and abs(tip[:, 0].mean()) < 0.05
    assert np.abs(place[(place[:, 2] > 0.5) & (place[:, 1] > 0.6)][:, 0]).max() < 0.16
    # The rest of the body stands as it was made.
    assert cKDTree(made).query(place[place[:, 2] < 0.1])[0].max() < 0.01


def test_it_bites_with_its_head_first_is_hit_and_dies_on_its_side(art):
    words = 'attack snap from high-left to low point planted weight 0.8\nphase low swing head 1.0 1 "snap at the legs"\nstrike low snap\n'
    data, report = embody.preview(program(("swing", "head", 0.8), ("hit", "body", 0.5), ("stagger", "body", 1.0), extra=words), art)
    low, bite, hit, stagger = report["intervals"]
    clip = Pose(data)
    feet = [f"{pair}_foot_{side}" for pair in bodies.PAIRS for side in ("right", "left")]
    rest = {name: clip.world(name, 0)[:3, 3] for name in (*feet, "head", "body")}
    # A bite lunges. At the moment it lands the head is further ahead of the body than at rest, and both are ahead of where they stood.
    assert bite["strike"] == "bite" and bite["start_s"] < bite["contact_s"] < bite["end_s"]
    at = clip.at(bite["contact_s"])
    head, body = clip.world("head", at)[:3, 3], clip.world("body", at)[:3, 3]
    assert body[2] > rest["body"][2] + 0.1 and head[2] - body[2] > rest["head"][2] - rest["body"][2] + 0.03 and head[1] < rest["head"][1]
    # Before that it gathers: the body goes back and down.
    gathered = clip.world("body", clip.at(bite["start_s"] + 0.25 * (bite["contact_s"] - bite["start_s"]) + 0.12))[:3, 3]
    assert gathered[2] < rest["body"][2] - 0.03 and gathered[1] < rest["body"][1] - 0.02
    # The hind feet push off from where they stand and the fore feet reach for the ground under the bite.
    assert all(np.allclose(clip.world(name, at)[:3, 3], rest[name], atol=4e-3) for name in feet[:2])
    assert all(clip.world(name, at)[2, 3] > rest[name][2] + 0.1 and abs(clip.world(name, at)[1, 3] - rest[name][1]) < 0.01 for name in feet[2:])
    # Everything is back where it stood when the bite is over, and through a blow and a stagger the feet never leave their place.
    for frame in range(clip.at(bite["end_s"]), clip.at(stagger["end_s"]), 4):
        assert all(np.allclose(clip.world(name, frame)[:3, 3], rest[name], atol=4e-3) for name in feet)
    flinch = clip.world("body", clip.at(hit["start_s"] + 0.16 * 0.5))[:3, 3]
    assert flinch[2] < rest["body"][2] - 0.03 and np.allclose(clip.world("body", clip.at(hit["end_s"]))[:3, 3], rest["body"], atol=2e-3)
    # An attack in words aims the head: this one goes for the legs with planted feet, later and lower than the bite.
    assert low["strike"] == "snap" and (low["contact_s"] - low["start_s"]) / 1.0 > (bite["contact_s"] - bite["start_s"]) / 0.8
    at = clip.at(low["contact_s"])
    assert clip.world("head", at)[1, 3] < head[1] - 0.03 and all(np.allclose(clip.world(name, at)[:3, 3], rest[name], atol=4e-3) for name in feet)

    data, report = embody.preview(program(("idle", "body", 1.0), ("fall", "body", 1.4)), art)
    clip = Pose(data)
    end = clip.world("body", len(clip.times) - 1)
    # It ends on its side: the body is as low as half its width allows and what was up now points sideways.
    assert end[1, 3] < 0.25 and end[1, 3] == pytest.approx(1.15 * report["joints"]["wide"], abs=0.01) and abs(end[1, 1]) < 0.1
    assert min(clip.world(name, len(clip.times) - 1)[1, 3] for name in feet) > 0.0


def test_gaits_and_proportions_are_named_settings():
    settings = resolve_settings()
    walk, run = settings.get("bodies.gait.walk"), settings.get("bodies.gait.run")
    assert bodies.Gait(**walk).lag == 0.25 and bodies.Gait(**run).lag == 0.5 and walk["duty"] > 0.5 > run["duty"]
    # A setting changes what is measured: a joint higher in the trunk.
    v, f = (np.asarray(x) for x in (beast().vertices, beast().faces))
    plain = bodies.measure(v, f, float(np.ptp(v[:, 1])), 4)[1]
    higher = bodies.measure(v, f, float(np.ptp(v[:, 1])), 4, settings=resolve_settings(run_overrides={"bodies": {"root": 0.9}}))[1]
    assert higher.hip[1] > plain.hip[1] + 0.03


def test_the_report_names_what_was_measured(art):
    _, report = embody.preview(program(("idle", "body", 1.0)), art)
    assert set(report["joints"]) >= {"height", "chest", "shoulder", "hip", "neck", "head", "nose", "tail", "limbs", "wide"} and report["kit"] == "embody-v1"
    assert json.dumps(report["joints"]) and set(report["joints"]["limbs"]) == {"hind_right", "hind_left", "fore_right", "fore_left"}


def test_an_upright_figure_keeps_its_program_its_joints_and_its_moves():
    """The raider as it compiled before any body could stand on four legs: where it is in its run, its cut, its parry and
    its fall. The numbers were taken from the code of that time. Only the cut has moved since: its back folds less, so the
    head stands a finger higher and the hips a little lower."""
    program = read(EXAMPLES / "armour" / "raider.forge")
    assert program.stands is None and program.revision == "636244f7df891a0b502cbce21674f43b7684c692ce472979dcd36d7ec39b8bbe"
    clip = Pose(biped.preview(program)[0])
    assert [node["name"] for node in clip.nodes] == [
        "body", "head", "right_eye", "thigh_right", "shin_right", "foot_right", "arm_right", "forearm_right", "hand_right", "left_eye", "thigh_left", "shin_left",
        "foot_left", "arm_left", "forearm_left", "hand_left", "helmet", "weapon", "offhand"]
    was = {
        0.4: [0.0, 0.46632, 0.67188, 0.105, 0.15549, 0.55017, -0.105, 0.085, 0.83313, -0.19657, 0.52245, 0.78563, 0.01756, 0.81332, 0.87755],
        1.3: [0.0, 0.43068, 2.6875, 0.105, 0.20752, 2.73957, -0.105, 0.085, 2.62479, -0.19795, 0.48656, 2.71143, 0.02061, 0.77737, 2.89344],
        2.2: [0.0, 0.39663, 4.11607, 0.1308, 0.08691, 4.15698, -0.1308, 0.085, 3.94985, 0.07545, 0.7194, 4.59533, 0.09029, 0.74656, 4.29613],
        2.9: [0.0, 0.41857, 4.03053, 0.1265, 0.085, 4.09575, -0.1351, 0.085, 3.95385, -0.09163, 0.79654, 4.36179, 0.0147, 0.79453, 4.17703],
        3.6: [0.0, 0.23696, 3.93805, 0.15861, 0.10277, 4.15232, -0.15456, 0.08994, 4.02053, -0.40685, 0.236, 4.10104, -0.08787, 0.58737, 3.75771],
        4.2: [0.0, 0.09185, 3.87645, 0.1867, 0.085, 4.20755, -0.1738, 0.085, 4.17315, -0.51451, 0.05475, 3.93203, -0.05146, 0.17497, 3.4847],
    }
    for seconds, places in was.items():
        now = [x for name in ("body", "foot_left", "foot_right", "hand_right", "head") for x in clip.world(name, clip.at(seconds))[:3, 3]]
        assert np.allclose(now, places, atol=2e-5), seconds


def test_the_example_reads_and_says_what_it_needs():
    wolf = read(EXAMPLES / "sculpt" / "wolf.forge")
    assert wolf.stands == 4 and wolf.kit == "armour" and parse(expanded_source(wolf)).revision == wolf.revision
    assert bodies.checked(wolf).keys() == {"body", "head"} and [attack.id for attack in wolf.attacks] == ["snap"]
