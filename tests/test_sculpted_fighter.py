"""A fighter whose body and equipment come from pictures, tested on a body made of capsules."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from text2model_forge.asset_language import embody, projected_paint, sculpting
from text2model_forge.asset_language.combat import CONTACT, STRIKES, matrix
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import expanded_source, parse, parse_patch, read
from text2model_forge.asset_language.timing import _accessor, _unpack_glb
from text2model_forge.hashing import sha256_file, sha256_json

FRONT, BACK, STEEL = (200, 40, 40), (40, 60, 200), (190, 200, 210)
WORDS = """asset 1 squire "Young squire"
style "Plain painted shapes"
part body skin - - plate #2F62C9
sculpt body 1.8 "A squire in a red coat" seed 3
part head skin body neck visor #8FA7C4
part weapon rigid_held body hand_right sword #E4EEF7
sculpt weapon 1.2 "A sword" grip 0.15
part shield rigid_mounted body forearm_left round #2F62C9
sculpt shield 0.8 "A shield"
"""


def inside(points, a, b, r):
    """Points within r of the segment from a to b."""
    a, d = np.array(a, float), np.subtract(b, a)
    t = np.clip((points - a) @ d / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(points - a - t[:, None] * d, axis=1) < r


SHOULDER, WRIST, ANKLE = (0.27, 1.42, 0), (0.62, 0.86, 0), (0.24, 0.12, 0)


def person(*worn):
    """One surface, 1.8 m tall, in an A-pose. Joints are known exactly."""
    limbs = [((0, 0.95, 0), (0, 1.38, 0), 0.19), ((0, 1.4, 0), (0, 1.55, 0), 0.07), ((0, 1.66, 0), (0, 1.68, 0), 0.12)]
    for s in (-1, 1):
        side = np.array([s, 1, 1])
        limbs += [(SHOULDER * side, WRIST * side, 0.055), (WRIST * side, (0.68 * s, 0.76, 0), 0.075),
                  ((0.11 * s, 0.9, 0), ANKLE * side, 0.085), ((0.24 * s, 0.07, 0), (0.24 * s, 0.07, 0.17), 0.07)]
        limbs += [(np.multiply(a, side), np.multiply(b, side), r) for a, b, r in worn]
    return skin(limbs, (-0.84, -0.06, -0.3), (86, 97, 34))


def skin(limbs, low, cells, size=0.02):
    """Join capsules the way a reconstruction does: one skin around their union."""
    low = np.array(low, float)
    grid = np.zeros(cells, bool)
    points = np.stack(np.meshgrid(*[np.arange(n) for n in grid.shape], indexing="ij"), axis=-1).reshape(-1, 3) * size + low
    grid.reshape(-1)[np.any([inside(points, *limb) for limb in limbs], axis=0)] = True
    quads = []
    for axis in range(3):
        step = np.eye(3, dtype=int)[axis]
        u, v = np.eye(3, dtype=int)[(axis + 1) % 3], np.eye(3, dtype=int)[(axis + 2) % 3]
        ahead = np.roll(grid, -1, axis)
        for solid, order in ((grid & ~ahead, (0, u, u + v, v)), (~grid & ahead, (0, v, u + v, u))):
            cell = np.argwhere(solid) + step
            quads.append(np.stack([cell + corner for corner in order], axis=1))
    quads = np.concatenate(quads)
    corners, index = np.unique(quads.reshape(-1, 3), axis=0, return_inverse=True)
    q = index.reshape(-1, 4)
    mesh = trimesh.Trimesh((corners - 0.5) * size + low, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), process=False)
    trimesh.smoothing.filter_humphrey(mesh, iterations=8)
    return mesh


def silhouette(mesh, colour, side=1, scale=400):
    """A flat drawing of the mesh from the front or the back."""
    v = mesh.vertices * (side, 1, 1)
    low, high = v.min(axis=0), v.max(axis=0)
    size = np.ceil((high - low)[:2] * scale).astype(int) + 1
    image = Image.new("RGBA", tuple(size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    flat = np.column_stack([(v[:, 0] - low[0]) * scale, (high[1] - v[:, 1]) * scale])
    for face in mesh.faces:
        draw.polygon([tuple(p) for p in flat[face]], fill=(*colour, 255))
    return image


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    root = tmp_path_factory.mktemp("art")
    parts = {"body": person()}
    for name, size in (("weapon", (0.12, 1.0, 0.05)), ("shield", (0.7, 1.0, 0.1))):
        box = trimesh.creation.box(size)
        for _ in range(4):
            box = box.subdivide()
        parts[name] = box
    for name, mesh in parts.items():
        (root / name).mkdir()
        mesh.export(root / name / "mesh.glb")
        silhouette(mesh, FRONT if name == "body" else STEEL).save(root / name / "front.png")
    silhouette(parts["body"], BACK, -1).save(root / "body" / "back.png")
    return root


class Pose:
    """Reads joint positions back out of a compiled clip."""

    def __init__(self, data):
        self.doc, self.blob = _unpack_glb(data)
        self.nodes = self.doc["nodes"]
        self.ids = {n["name"]: i for i, n in enumerate(self.nodes)}
        self.parent = {c: i for i, n in enumerate(self.nodes) for c in n.get("children", [])}
        (clip,) = self.doc["animations"]
        self.tracks = {(c["target"]["node"], c["target"]["path"]): clip["samplers"][c["sampler"]] for c in clip["channels"]}
        self.times = _accessor(self.doc, self.blob, next(iter(self.tracks.values()))["input"], "SCALAR").ravel()

    def at(self, seconds):
        return int(np.abs(self.times - seconds).argmin())

    def world(self, name, frame):
        m, i = np.eye(4), self.ids[name]
        while i is not None:
            value = {}
            for path, rest, kind in (("rotation", (0, 0, 0, 1), "VEC4"), ("translation", (0, 0, 0), "VEC3"), ("scale", (1, 1, 1), "VEC3")):
                track = self.tracks.get((i, path))
                value[path] = _accessor(self.doc, self.blob, track["output"], kind)[frame] if track else self.nodes[i].get(path, rest)
            local = np.eye(4)
            local[:3, :3], local[:3, 3] = matrix(value["rotation"]) @ np.diag(value["scale"]), value["translation"]
            m, i = local @ m, self.parent.get(i)
        return m


def program(*phases, extra=""):
    lines = [f'phase p{i} {a} {t} {s} 1 "{a}"' + (f"\nstrike p{i} {k}" if k else "") for i, (a, t, s, k) in enumerate(phases)]
    return parse(WORDS + extra + "\n".join(lines) + "\n")


def test_joints_come_from_the_shape(art):
    v, f = embody._load(art / "body" / "mesh.glb")
    _, joints = embody.measure(v, f, 1.8)
    assert joints.height == 1.8
    assert np.allclose(joints.shoulder[:2], SHOULDER[:2], atol=0.07)
    assert np.allclose(joints.wrist[:2], WRIST[:2], atol=0.07)
    assert joints.ankle[0] == pytest.approx(ANKLE[0], abs=0.03)
    # The body is the same from both sides, so its joints are too, and a hint in the program wins.
    hinted = embody.measure(v, f, 1.8, {"wrist": (0.3, 0.5, 0.0)})[1]
    assert np.allclose(hinted.wrist[:2], (0.54, 0.9))
    with pytest.raises(ValueError, match="unknown landmarks"):
        embody.measure(v, f, 1.8, {"tail": (0, 0, 0)})


def test_shoulder_armour_does_not_lower_the_shoulder(tmp_path):
    # Plates hide the armpit down to the elbow, a skirt hides the hips and spikes stand on the plates.
    mesh = person(((0.24, 1.38, 0), (0.44, 1.18, 0), 0.13), ((0.1, 0.9, 0), (0.2, 0.7, 0), 0.12), ((0.42, 1.3, 0), (0.52, 1.44, 0), 0.03))
    mesh.export(tmp_path / "mesh.glb")
    _, joints = embody.measure(*embody._load(tmp_path / "mesh.glb"), 1.8)
    assert np.allclose(joints.shoulder[:2], SHOULDER[:2], atol=0.08)
    assert np.allclose(joints.wrist[:2], WRIST[:2], atol=0.07)
    assert joints.shoulder[1] < joints.neck[0] < 1.6


def test_a_fist_and_not_a_wrist_reaches_the_grip(art):
    lines = WORDS.replace('part shield rigid_mounted body forearm_left round #2F62C9\nsculpt shield 0.8 "A shield"\n', "").replace("part body", "stance ready\npart body")
    data, report = embody.preview(parse(lines + 'phase a swing weapon 1.0 1 "a"\nstrike a cleave\n'), art)
    clip = Pose(data)
    frame = clip.at(report["intervals"][0]["contact_s"])
    haft, left = clip.world("weapon", frame), clip.world("hand_left", frame)
    fist = left @ np.append(embody.GRIP.T @ (0, -embody.PALM * 1.8, 0), 1)
    axis = haft[:3, 1] / np.linalg.norm(haft[:3, 1])
    off = fist[:3] - haft[:3, 3]
    assert np.linalg.norm(off - np.dot(off, axis) * axis) < 0.06


def test_a_finer_mesh_on_one_side_does_not_move_the_skeleton(art):
    v, f = embody._load(art / "body" / "mesh.glb")
    mesh = trimesh.Trimesh(v, f, process=False)
    mesh = mesh.subdivide(np.flatnonzero(mesh.triangles_center[:, 0] > 0.1))
    even, before = embody.measure(v, f, 1.8)
    uneven, after = embody.measure(np.asarray(mesh.vertices), np.asarray(mesh.faces), 1.8)
    assert abs(even[:, 0].min() + even[:, 0].max()) < 0.03 and abs(uneven[:, 0].min() + uneven[:, 0].max()) < 0.03
    assert np.allclose(before.wrist, after.wrist, atol=0.02)


def test_a_body_with_its_arms_down_is_refused():
    column = trimesh.creation.capsule(height=1.4, radius=0.2)
    column.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [0, 1, 0]))
    with pytest.raises(ValueError, match="arm touches the body"):
        embody.measure(np.asarray(column.vertices), np.asarray(column.faces), 1.8)


def test_a_body_whose_hands_are_not_where_it_holds_things_is_refused(art):
    v, f = embody._load(art / "body" / "mesh.glb")
    embody.measure(v, f, 1.8, held=True)
    # The right arm is turned up at the shoulder, as if it pointed at somebody.
    turned, arm = v.copy(), (v[:, 0] < -SHOULDER[0]) & (v[:, 1] > 0.6)
    x, y, lift = v[arm, 0] + SHOULDER[0], v[arm, 1] - SHOULDER[1], -0.6
    turned[arm, 0], turned[arm, 1] = x * np.cos(lift) - y * np.sin(lift) - SHOULDER[0], x * np.sin(lift) + y * np.cos(lift) + SHOULDER[1]
    with pytest.raises(ValueError, match="no hand where"):
        embody.measure(turned, f, 1.8, held=True)
    # Without anything to hold nothing floats, so such a body is only measured.
    embody.measure(turned, f, 1.8)


def test_sculpted_fighter_is_one_textured_skinned_clip(art):
    data, report = embody.preview(program(("idle", "body", 1.0, None), ("swing", "weapon", 0.8, "slash"), ("stagger", "body", 1.0, None)), art)
    doc, blob = _unpack_glb(data)
    assert report["binding"]["method"] == "volume-local"
    assert report["paint"]["front_overlap"] > 0.95 and report["paint"]["back_overlap"] > 0.95
    assert {m["name"] for m in doc["meshes"]} == {"figure", "weapon", "shield"}
    figure = next(m for m in doc["meshes"] if m["name"] == "figure")["primitives"][0]
    weights = _accessor(doc, blob, figure["attributes"]["WEIGHTS_0"], "VEC4")
    assert np.allclose(weights.sum(axis=1), 1, atol=1e-5)
    # Every mesh reads an ordinary texture. Nothing depends on vertex colours or a custom shader.
    assert all("baseColorTexture" in m["pbrMetallicRoughness"] for m in doc["materials"])
    assert not any("COLOR_0" in p["attributes"] for m in doc["meshes"] for p in m["primitives"])
    joints = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    assert joints == list(embody.BONES)
    # Skin near each hand follows that hand.
    place = _accessor(doc, blob, figure["attributes"]["POSITION"], "VEC3")
    entry = doc["accessors"][figure["attributes"]["JOINTS_0"]]
    owner = np.frombuffer(blob, "<u2", 4 * entry["count"], doc["bufferViews"][entry["bufferView"]]["byteOffset"]).reshape(-1, 4)
    for side, s in (("right", -1), ("left", 1)):
        fist = s * place[:, 0] > 0.68
        lead = owner[fist][np.arange(fist.sum()), weights[fist].argmax(axis=1)]
        assert (lead == joints.index("hand_" + side)).mean() > 0.95


def test_sculpted_parts_need_words_for_everything_that_is_held(art):
    bare = WORDS.replace('sculpt shield 0.8 "A shield"\n', "")
    with pytest.raises(ValueError, match="sculpt line for shield"):
        embody.preview(parse(bare), art)


def test_each_side_reads_its_own_drawing(art):
    v, f = embody._load(art / "body" / "mesh.glb")
    with Image.open(art / "body" / "front.png") as front, Image.open(art / "body" / "back.png") as back:
        coat = projected_paint.paint(v, f, {0: front, 180: back})
    texture = np.asarray(coat.image, float)
    normal = projected_paint.normals(v, f)[coat.source]
    h, w = texture.shape[:2]
    pixels = texture[np.clip((coat.uv[:, 1] * h).astype(int), 0, h - 1), np.clip((coat.uv[:, 0] * w).astype(int), 0, w - 1)]
    assert np.abs(pixels[normal[:, 2] > 0.7] - FRONT).max() < 12
    assert np.abs(pixels[normal[:, 2] < -0.7] - BACK).max() < 12
    # The sides are in neither drawing. They mix what surrounds them and never show the empty backdrop.
    side = pixels[np.abs(normal[:, 2]) < 0.05]
    assert len(side) and side.min(axis=1).max() < 90
    # The split mesh still covers every triangle of the original in its own order.
    assert np.array_equal(coat.source[coat.faces], f)


def test_named_strikes_belong_to_their_weapon():
    with pytest.raises(ValueError, match="a strike belongs to a swing"):
        program(("idle", "body", 1.0, "slash"))
    with pytest.raises(ValueError, match="unknown strike"):
        embody.preview(program(("swing", "weapon", 0.8, "tickle")), None)
    with pytest.raises(ValueError, match="needs a offhand|needs an offhand"):
        embody.biped.combat.score(type("A", (), {"shapes": {"weapon": "sword"}})(), "swing", "flurry")
    assert set(STRIKES) <= set(CONTACT)


def test_new_words_round_trip_and_old_programs_keep_their_revision():
    source = WORDS + 'landmark body wrist 0.3 0.5 0\nphase a swing weapon 0.8 1 "hit"\nstrike a slam\n'
    first = parse(source)
    again = parse(expanded_source(first))
    assert again == first and again.revision == first.revision
    assert first.parts[0].landmarks == {"wrist": (0.3, 0.5, 0.0)} and first.phases[0].strike == "slam"
    plain = parse('asset 1 old "An old one"\npart body skin - - plate #112233\n')
    # Fields that were added later stay out of the hashed form.
    assert not {"style", "places", "scatters"} & set(plain.model_dump()) and not {"sculpt", "picture", "landmarks"} & set(plain.model_dump()["parts"][0])
    patch = parse_patch(f'from {first.revision}\nsculpt weapon 1.4 "A longer sword" seed 9 grip 0.2\nstyle "Darker"\nstrike a thrust\n')
    changed = apply(first, patch)
    weapon = next(p for p in changed.parts if p.id == "weapon")
    assert (weapon.sculpt.size, weapon.sculpt.seed, changed.style, changed.phases[0].strike) == (1.4, 9, "Darker", "thrust")


def test_programs_of_one_set_share_their_style(tmp_path):
    (tmp_path / "style.forge").write_text('# one look for the whole set\nstyle "Painted"\n', encoding="utf-8")
    (tmp_path / "units").mkdir()
    path = tmp_path / "units" / "bowman.forge"
    path.write_text(BOWMAN.replace("part body", 'include "../style.forge"\npart body', 1), encoding="utf-8")
    shared = read(path)
    # The revision covers the lines, not where they came from.
    assert shared.style == "Painted" and shared.revision == parse(expanded_source(shared)).revision
    assert "include" not in expanded_source(shared)
    # What one figure says about itself wins over what its set shares.
    (tmp_path / "style.forge").write_text('style "Painted"\ntemper weight 0.5\n', encoding="utf-8")
    path.write_text(path.read_text(encoding="utf-8").replace("part body", "temper weight -0.5\npart body", 1), encoding="utf-8")
    light = read(path)
    assert (light.style, light.temper.weight) == ("Painted", -0.5)
    (tmp_path / "style.forge").write_text('include "other.forge"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="shared lines only"):
        read(path)


def test_a_program_leaves_out_what_its_set_shares(tmp_path):
    (tmp_path / "crew.forge").write_text('style "Painted"\ndress "All of it hung with wet nets"\ntrail #A050C8 seconds 0.1\n', encoding="utf-8")
    sailor = tmp_path / "sailor.forge"
    sailor.write_text('include "crew.forge"\n'.join(WORDS.replace('style "Plain painted shapes"\n', "|").split("|")), encoding="utf-8")
    assert read(sailor).dress and read(sailor).trail
    # From a file that is included, and through a program this one is like.
    sailor.write_text(sailor.read_text(encoding="utf-8").replace("part body", "without dress\npart body", 1), encoding="utf-8")
    dry = read(sailor)
    assert dry.dress is None and dry.trail and dry.style == "Painted" and "without" not in expanded_source(dry)
    captain = tmp_path / "captain.forge"
    captain.write_text('asset 1 captain "The captain"\nlike "sailor.forge"\nwithout trail\n', encoding="utf-8")
    assert (read(captain).dress, read(captain).trail, read(captain).style) == (None, None, "Painted")
    for line, reason in (("without weapon", "does not know weapon"), ('without dress\ndress "Silk"', "says dress itself")):
        captain.write_text(f'asset 1 captain "The captain"\nlike "sailor.forge"\n{line}\n', encoding="utf-8")
        with pytest.raises(ValueError, match=reason):
            read(captain)


def test_a_drawing_is_told_what_it_shows_and_not_the_title_of_the_figure(tmp_path):
    """A title tells a story, and an image model draws every word of it: a mender of nets came hung with nets."""
    story = parse(WORDS.replace('"Young squire"', '"Mender of the green nets"'))
    said = parse(WORDS.replace('"Young squire"', '"Mender of the green nets"').replace("part body", 'called "Old fisherman"\npart body', 1))
    before, after = (sculpting.prompt(p, p.parts[0]) for p in (story, said))
    assert "mender of the green nets" in before[0] and before[1] != "green"
    assert "old fisherman" in after[0] and "nets" not in after[0]
    # Everything else about the words stays. The backdrop follows what is drawn: nothing green is left to keep clear of.
    assert after[0].replace("old fisherman", "squire").split("Soft even light")[0] == before[0].replace("mender of the green nets", "squire").split("Soft even light")[0]
    assert parse(expanded_source(said)) == said and "called" not in story.model_dump()
    # What is held never hears the title.
    assert sculpting.prompt(story, story.parts[2])[0].split("Soft even")[0] == sculpting.prompt(said, said.parts[2])[0].split("Soft even")[0]
    # A rank that starts from this body asks for the base in the words it was drawn with.
    (tmp_path / "old.forge").write_text(expanded_source(said), encoding="utf-8")
    (tmp_path / "rank.forge").write_text('asset 1 rank "The mender comes back"\nlike "old.forge"\nsculpt body 1.8 "In a blue coat"\n', encoding="utf-8")
    rank = read(tmp_path / "rank.forge")
    assert rank.parts[0].base.figure == "Old fisherman" and rank.called == "Old fisherman"


def test_backdrop_seen_through_a_fist_is_painted_over():
    view = Image.new("RGBA", (200, 300), (70, 120, 60, 255))
    draw = ImageDraw.Draw(view)
    draw.ellipse((90, 140, 99, 149), fill=(205, 145, 212, 255))  # washed-out magenta
    draw.rectangle((20, 200, 180, 280), fill=(60, 20, 45, 255))  # dark plum cloth of a similar hue
    closed = np.asarray(sculpting.close_gaps(view, "magenta"))
    assert np.abs(closed[145, 95, :3].astype(int) - (70, 120, 60)).max() < 3
    assert np.array_equal(closed[200:281, 20:181], np.asarray(view)[200:281, 20:181])


def test_light_of_the_backdrop_is_taken_off_the_subject():
    """A bare oak on a magenta screen came back with a crown of magenta leaves."""
    paints = {"leaf": (150, 60, 140), "needle": (40, 70, 80), "bark": (90, 70, 50), "blood": (140, 25, 30)}
    row = np.array([[(*rgb, 255) for rgb in paints.values()]], np.uint8)
    leaf, needle, bark, blood = np.asarray(sculpting.without_spill(Image.fromarray(row), "magenta"))[0, :, :3].tolist()
    assert leaf == [70, 60, 60] and needle == [40, 70, 80] and bark == [90, 70, 50]
    assert np.abs(np.subtract(blood, paints["blood"])).max() <= 5
    wheel = Image.new("RGBA", (60, 60), (90, 70, 50, 255))
    wheel.paste((190, 60, 185, 255), (20, 20, 40, 40))
    opened = np.asarray(sculpting.without_spill(wheel, "magenta"))[:, :, 3]
    assert not opened[20:40, 20:40].any() and opened[:18].all()


def test_a_glow_painted_onto_the_backdrop_is_cut_away():
    view = Image.new("RGBA", (300, 300), (255, 255, 255, 0))
    draw = ImageDraw.Draw(view)
    draw.ellipse((65, 45, 235, 255), fill=(80, 150, 70, 255))  # backdrop lit by the gem
    draw.rectangle((90, 60, 210, 240), fill=(230, 90, 20, 255))
    gem = sculpting.close_gaps(view, "green")
    alpha = np.asarray(gem)[:, :, 3]
    assert (alpha[60:241, 90:211] == 255).all() and (alpha > 0).sum() < 1.06 * 181 * 121
    # A subject in the colour of the backdrop is the subject, not a glow.
    leaf = Image.new("RGBA", (300, 300), (255, 255, 255, 0))
    ImageDraw.Draw(leaf).ellipse((20, 20, 280, 280), fill=(80, 150, 70, 255))
    assert np.array_equal(np.asarray(sculpting.close_gaps(leaf, "green")), np.asarray(leaf))


def test_ground_painted_under_the_feet_is_cut_away():
    view = Image.new("RGBA", (300, 600), (255, 255, 255, 0))
    draw = ImageDraw.Draw(view)
    draw.rectangle((60, 0, 240, 560), fill=(110, 80, 60, 255))
    draw.rectangle((60, 300, 240, 400), fill=(40, 90, 50, 255))  # a green sash well above the ground
    draw.ellipse((200, 550, 296, 596), fill=(34, 70, 20, 255))  # grass touching a boot
    draw.ellipse((4, 570, 30, 590), fill=(60, 50, 40, 255))  # a clod that touches nothing
    bare = sculpting.clear_floor(view, "green")
    assert bare.width == 181 and bare.height <= 563
    assert (np.asarray(bare)[350, 90, :3] == (40, 90, 50)).all()


def test_the_shadow_of_a_spear_is_not_part_of_it():
    """The darkest part of a cast shadow stayed beside the foot of a spear and became a hook."""
    screen, size = (36, 122, 56), (300, 600)
    drawing = Image.new("RGB", size, screen)
    draw = ImageDraw.Draw(drawing)
    for step in range(100):  # from almost black at the foot to a light shade
        shade = tuple(round(c * (0.04 + 0.6 * step / 100)) for c in screen)
        draw.rectangle((150 + step, 548 - step // 3, 151 + step, 560 - step // 3), fill=shade)
    draw.rectangle((140, 20, 160, 560), fill=(120, 84, 50))
    draw.rectangle((140, 200, 160, 260), fill=(2, 7, 3))  # a band of black leather
    # A key finds the light part of the shadow.
    solid = np.abs(np.asarray(drawing).astype(int) - screen).max(axis=2) > 80
    cutout = Image.fromarray(np.dstack([np.asarray(drawing), 255 * solid.astype(np.uint8)]))
    assert np.asarray(cutout)[555, 164, 3] == 255
    bare = np.asarray(sculpting.without_shadow(cutout, drawing))[:, :, 3] > 0
    assert not bare[:, 165:].any() and bare[20:560, 142:159].all()


def test_a_drawn_bow_loses_its_string_and_arrow():
    view = Image.new("RGBA", (400, 800), (255, 255, 255, 0))
    draw = ImageDraw.Draw(view)
    draw.arc((60, 40, 640, 760), 95, 265, fill=(90, 60, 40, 255), width=40)
    draw.line((330, 45, 330, 755), fill=(230, 230, 220, 255), width=5)
    draw.line((40, 400, 390, 400), fill=(150, 120, 80, 255), width=6)
    draw.polygon([(20, 400), (50, 380), (50, 420)], fill=(180, 180, 190, 255))
    bare = np.asarray(sculpting.without_lines(view))[:, :, 3] >= 128
    # Only the stave is left: nothing where the string and the arrow were, and both ends still reach up and down.
    assert bare.shape[0] > 690 and bare.shape[1] < 330
    assert not bare[200:-200, -80:].any()
    wood = (np.asarray(view)[:, :, :3] == (90, 60, 40)).all(axis=2).sum()
    assert abs(bare.sum() / wood - 1) < 0.1
    words, _ = sculpting.prompt(parse(BOWMAN), parse(BOWMAN).parts[2])
    assert "string on the right" in words and "no arrow" in words


@pytest.mark.parametrize("brief, drawn", [
    ("Deserter with a longbow", "same deserter shown"),
    ("Old master of the bow", "same old master shown"),
    ("Bowman with a red cloak", "same bowman with a red cloak shown"),
])
def test_the_body_is_drawn_without_the_bow_that_its_name_mentions(brief, drawn):
    """A deserter with a longbow was drawn with one leaning on him, and the finished figure had two."""
    named = parse(BOWMAN.replace('"Bowman"', f'"{brief}"'))
    assert drawn in sculpting.prompt(named, named.parts[0])[0]


def test_the_string_meets_both_tips_of_a_bow_that_curves_sideways(tmp_path):
    """The geometry of a side view curved the limbs out of their plane, so the string hung in the air beside them."""
    stave = trimesh.creation.box((0.05, 1.0, 0.04))
    for _ in range(4):
        stave = stave.subdivide()
    along = stave.vertices[:, 1] * 2
    stave.vertices += np.column_stack([0.2 * along**2, np.zeros(len(along)), 0.1 * along**2 + 0.02 * along])
    stave.export(tmp_path / "mesh.glb")
    silhouette(stave, STEEL).save(tmp_path / "front.png")
    points, _ = embody._bow(tmp_path)
    y, z = embody.folk.BOW_TIP
    for end in ((0, y, z), (0, -y, z), (0, 0, 0)):
        assert np.linalg.norm(points - end, axis=1).min() < 0.03


def test_a_weapon_drawn_upside_down_is_turned():
    def drawn(*boxes):
        view = Image.new("RGBA", (200, 600), (255, 255, 255, 0))
        for box, colour in boxes:
            ImageDraw.Draw(view).rectangle(box, fill=(*colour, 255))
        return view.crop(view.getbbox())

    grip, steel = (90, 50, 30), (200, 205, 210)
    sword = drawn(((92, 0, 108, 150), grip), ((20, 150, 180, 175), steel), ((75, 175, 125, 599), steel))
    axe = drawn(((90, 0, 110, 599), grip), ((10, 20, 190, 180), steel))
    cleaver = drawn(((85, 0, 115, 160), grip), ((60, 160, 140, 599), steel))
    for shape, wrong, right in (("sword", sword, sword.rotate(180)), ("axe", axe.rotate(180), axe), ("dagger", cleaver, cleaver.rotate(180))):
        assert np.array_equal(np.asarray(sculpting.upright(wrong, shape)), np.asarray(right))
        assert np.array_equal(np.asarray(sculpting.upright(right, shape)), np.asarray(right))
    # A shield or a body has no handle end.
    assert sculpting.upright(sword, "round") is sword


def test_a_sheet_splits_into_front_and_back():
    sheet = Image.new("RGBA", (600, 300), (0, 255, 0, 0))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((50, 20, 200, 280), fill=(*FRONT, 255))
    draw.rectangle((380, 20, 530, 280), fill=(*BACK, 255))
    draw.rectangle((205, 30, 212, 60), fill=(9, 9, 9, 255))  # a loose arrow beside the first figure
    front, back = sculpting.figures(sheet, 2)
    assert front.getpixel((60, 100))[:3] == FRONT and back.getpixel((60, 100))[:3] == BACK
    assert front.width > back.width
    with pytest.raises(ValueError, match="Try another seed"):
        sculpting.figures(sheet.crop((0, 0, 300, 300)), 2)


BOWMAN = """asset 1 bowman "Bowman"
part body skin - - leather #2C4F9E
sculpt body 1.8 "A blue coat"
part head skin body neck hood #2C4F9E
part bow rigid_held body hand_left recurve #6E4A2E
sculpt bow 1.3 "A dark wooden bow"
phase aim shoot bow 1 1 "loose an arrow"
"""


@pytest.fixture
def tmp_path(tmp_path):
    """The folder of one program in a work folder of its own: programs that share one help themselves to each other's pieces."""
    folder = tmp_path / "art" / "program"
    folder.mkdir(parents=True)
    return folder


class FakeComfy:
    calls: list = []

    def __init__(self, *_, **__):
        pass

    def upload_image(self, name, data, subfolder):
        FakeComfy.calls.append((name, len(data)))
        return f"{subfolder}/{name}"

    def generate(self, *, workflow, destination, timeout_seconds):
        FakeComfy.calls.append(workflow)
        destination.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (900, 600), (0, 255, 0))
        draw = ImageDraw.Draw(image)
        for x in (100, 560):
            draw.rectangle((x, 60, x + 200, 540), fill=(190, 60, 60))
        image.save(destination / "drawing.png")
        return [destination / "drawing.png"]


def test_a_program_says_that_a_drawing_was_the_right_way_up(tmp_path, monkeypatch):
    class Candlestick(FakeComfy):
        def generate(self, *, workflow, destination, timeout_seconds):
            FakeComfy.calls.append(workflow)
            destination.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (400, 900), (0, 255, 0))
            draw = ImageDraw.Draw(image)
            draw.rectangle((190, 50, 210, 700), fill=(190, 60, 60))
            draw.rectangle((80, 700, 320, 850), fill=(60, 60, 190))
            image.save(destination / "drawing.png")
            return [destination / "drawing.png"]

    monkeypatch.setattr(sculpting, "StudioComfyClient", Candlestick)
    FakeComfy.calls = []
    words = WORDS.replace("hand_right sword", "hand_right maul").replace('sculpt weapon 1.2 "A sword" grip 0.15', 'sculpt weapon 1.9 "An iron candlestick" grip 0.5')

    def foot(source):
        drawing = sculpting.sculpt(parse(source), tmp_path, parts=["weapon"], stop_after="drawing")["parts"]["weapon"]["drawing"]
        view = np.asarray(Image.open(tmp_path / "weapon" / "front.png"))[:, :, 3] >= 128
        return drawing, "below" if view[-20:].sum() > view[:20].sum() else "above"

    # The foot is the heavy end, so the forge takes it for the head of a club.
    assert foot(words)[1] == "above"
    kept = words.replace("grip 0.5", "grip 0.5 way drawn")
    drawing, where = foot(kept)
    assert where == "below" and drawing["cut_again"] and len(FakeComfy.calls) == 1
    assert "way drawn" in expanded_source(parse(kept)) and "way" not in expanded_source(parse(words))
    assert "cut_again" not in foot(kept)[0]
    with pytest.raises(ValueError, match="drawn"):
        parse(words.replace("grip 0.5", "grip 0.5 way up"))


def test_drawings_are_reused_until_their_words_change(tmp_path, monkeypatch):
    monkeypatch.setattr(sculpting, "StudioComfyClient", FakeComfy)
    FakeComfy.calls = []
    squire = program()
    report = sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing")
    assert "Plain painted shapes" in report["parts"]["body"]["drawing"]["prompt"] and len(FakeComfy.calls) == 1
    assert (tmp_path / "body" / "front.png").is_file() and (tmp_path / "body" / "back.png").is_file()
    assert sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing")["parts"]["body"]["drawing"]["reused"]
    assert len(FakeComfy.calls) == 1
    # A better cutter works on the kept drawing.
    monkeypatch.setattr(sculpting, "CUTTING", sculpting.CUTTING + 1)
    assert sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing")["parts"]["body"]["drawing"]["cut_again"]
    assert "cut_again" not in sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing")["parts"]["body"]["drawing"]
    # Unless the older cut is good enough for a finished set. Without its cutout a kept drawing is cut again and not drawn.
    monkeypatch.setattr(sculpting, "STILL_GOOD", (sculpting.CUTTING,))
    monkeypatch.setattr(sculpting, "CUTTING", sculpting.CUTTING + 1)
    assert "cut_again" not in sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing")["parts"]["body"]["drawing"]
    (tmp_path / "body" / "front.png").unlink()
    again = sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing")["parts"]["body"]["drawing"]
    assert again["cut_again"] and again["cutting"] == sculpting.CUTTING and (tmp_path / "body" / "front.png").is_file()
    assert len(FakeComfy.calls) == 1
    # New words draw again. A dry run and a list of tries never touch the chosen picture.
    other = parse(expanded_source(squire).replace("red coat", "brown coat"))
    assert sculpting.sculpt(other, tmp_path, parts=["body"], dry_run=True)["parts"]["body"]["drawing"]["status"] == "dry_run"
    before = (tmp_path / "body" / "front.png").read_bytes()
    tries = sculpting.sculpt(other, tmp_path, parts=["body"], tries=2)["parts"]["body"]["tries"]
    assert list(tries) == ["3", "4"] and len(FakeComfy.calls) == 3
    assert (tmp_path / "body" / "front.png").read_bytes() == before
    with pytest.raises(ValueError, match="only draws"):
        sculpting.sculpt(other, tmp_path, parts=["body"], tries=2, review=True)
    with pytest.raises(ValueError, match="no sculpt, picture or scan line for head"):
        sculpting.sculpt(squire, tmp_path, parts=["head"])


def test_a_piece_another_program_of_the_pack_has_is_not_made_again(tmp_path, monkeypatch):
    """Two grounds with the same fir drew and shaped it twice."""
    monkeypatch.setattr(sculpting, "StudioComfyClient", FakeComfy)
    FakeComfy.calls = []
    squire = program()
    make = lambda who, name: sculpting.sculpt(who, tmp_path / name, parts=["body"], stop_after="drawing")["parts"]["body"]["drawing"]  # noqa: E731
    make(squire, "first")
    (tmp_path / "first" / "body" / "mesh.glb").write_bytes(b"its model")
    assert make(squire, "second")["reused"] and len(FakeComfy.calls) == 1
    assert (tmp_path / "second" / "body" / "mesh.glb").read_bytes() == b"its model"
    # Other words are another piece, and a drawing the reviewer refused is not handed on.
    other = parse(expanded_source(squire).replace("red coat", "brown coat"))
    assert "reused" not in make(other, "third") and len(FakeComfy.calls) == 2
    receipt = tmp_path / "third" / "body" / "drawing.json"
    receipt.write_text(json.dumps({**json.loads(receipt.read_text(encoding="utf-8")), "refuted": "not so"}), encoding="utf-8")
    assert "reused" not in make(other, "fourth") and len(FakeComfy.calls) == 3


def test_a_sword_with_two_ends_is_drawn_again(tmp_path, monkeypatch):
    class Smith(FakeComfy):
        guards = [330, 500]  # the first sword has its crossguard in the middle

        def generate(self, *, workflow, destination, timeout_seconds):
            FakeComfy.calls.append(workflow)
            destination.mkdir(parents=True, exist_ok=True)
            image, path = Image.new("RGB", (400, 700), (0, 255, 0)), destination / f"{len(FakeComfy.calls)}.png"
            draw = ImageDraw.Draw(image)
            draw.rectangle((180, 50, 220, 650), fill=(190, 195, 205))
            guard = Smith.guards[min(len(FakeComfy.calls), len(Smith.guards)) - 1]
            draw.rectangle((120, guard, 280, guard + 20), fill=(120, 80, 60))
            image.save(path)
            return [path]

    monkeypatch.setattr(sculpting, "StudioComfyClient", Smith)
    FakeComfy.calls = []
    squire = program()
    draw = lambda: sculpting.sculpt(squire, tmp_path, parts=["weapon"], stop_after="drawing")["parts"]["weapon"]["drawing"]  # noqa: E731
    drawing = draw()
    assert len(FakeComfy.calls) == 2 and "fault" not in drawing
    assert drawing["refused"] == [{"seed": drawing["seed"], "reason": "the crossguard is in the middle, so the blade has two ends"}]
    assert drawing["drawn_seed"] != drawing["seed"]
    assert draw()["reused"] and len(FakeComfy.calls) == 2
    # When no seed helps, the last drawing stays and says what is wrong with it.
    Smith.guards, FakeComfy.calls = [330], []
    (tmp_path / "weapon" / "drawing.json").unlink()
    assert "two ends" in draw()["fault"] and len(FakeComfy.calls) == 4


def test_a_bow_that_shows_no_curve_is_refused():
    straight, bent = (Image.new("RGBA", (wide, 1000), (90, 60, 30, 255)) for wide in (54, 175))
    assert sculpting.fault(straight, "recurve") == "the bow shows no curve" and sculpting.fault(bent, "recurve") is None
    assert sculpting.fault(straight, "maul") is None


def test_a_drawing_the_reviewer_refuses_is_drawn_again(tmp_path, monkeypatch):
    """A goblin came out pink. No measurement sees that, so a program can say what a drawing must show."""
    asked, skins = [], iter(["fail", "pass"])

    class Judge:
        model = "tiny-eye"

        def visual(self, check, views):
            asked.append(check.question)
            answer = next(skins) if "red coat" in check.question else "pass"
            return SimpleNamespace(result=answer, detail="a coat")

    monkeypatch.setattr(sculpting, "StudioComfyClient", FakeComfy)
    monkeypatch.setattr(sculpting, "_unload", lambda url: None)
    monkeypatch.setattr(sculpting.reviewing, "reviewer", lambda settings: Judge())
    monkeypatch.setattr(sculpting.reviewing, "release", lambda judge, settings: None)
    FakeComfy.calls = []
    source = expanded_source(program())
    squire = parse(source + 'must body "The coat is a red coat"\n')
    assert parse(expanded_source(squire)) == squire and "facts" not in parse(source).parts[0].model_dump()
    look = lambda: sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing", review=True)["parts"]["body"]["drawing"]  # noqa: E731
    drawing = look()
    assert len(FakeComfy.calls) == 2 and drawing["drawn_seed"] == drawing["seed"] + 101
    assert drawing["refused"] == [{"seed": drawing["seed"], "reason": "not so: The coat is a red coat"}]
    assert {a["answer"] for a in drawing["review"]["facts"].values()} == {"pass"} and "refuted" not in drawing
    # What has been answered is not asked again, and an answered drawing is not drawn again.
    count = len(asked)
    assert look()["review"]["model"] == "tiny-eye" and len(asked) == count == 4 and len(FakeComfy.calls) == 2
    with pytest.raises(ValueError, match="needs a sculpt or picture"):
        parse(source + 'must head "It wears a visor"\n')


def test_a_drawing_can_start_from_another_one(tmp_path, monkeypatch):
    """Three states of one gate were three different gates, and soldiers of one army had different builds."""
    monkeypatch.setattr(sculpting, "StudioComfyClient", FakeComfy)
    FakeComfy.calls = []
    source = expanded_source(program())
    shared = 'base body "A strong soldier in plain mail" seed 8 keep 0.6\n'
    squire = parse(source + shared)
    assert parse(expanded_source(squire)) == squire and "base" not in parse(source).parts[0].model_dump()
    draw = lambda who, name: sculpting.sculpt(who, tmp_path / name, parts=["body"], stop_after="drawing")["parts"]["body"]["drawing"]  # noqa: E731
    draw(squire, "squire")
    base, (name, _), drawing = FakeComfy.calls
    assert "plain mail" in base["4"]["inputs"]["text"] and base["7"]["inputs"]["denoise"] == 1
    assert drawing["10"]["inputs"]["image"].endswith(name) and drawing["7"]["inputs"]["denoise"] == pytest.approx(0.4)
    assert "red coat" in drawing["4"]["inputs"]["text"] and drawing["7"]["inputs"]["latent_image"] == ["6", 0]
    # The next one of the set uses the same base and draws only itself.
    guard = parse(source.replace("red coat", "brown coat").replace('asset 1 squire', 'asset 1 guard') + shared)
    draw(guard, "guard")
    assert len(FakeComfy.calls) == 5 and FakeComfy.calls[3][0] == name
    assert draw(guard, "guard")["reused"] and len(FakeComfy.calls) == 5
    with pytest.raises(ValueError, match="base names an unknown part: tail"):
        parse(source + 'base tail "A tail"\n')


def test_a_base_can_be_the_part_of_another_program(tmp_path):
    (tmp_path / "gate.forge").write_text('asset 1 gate "G"\npart gate static - - stone #55565A\nsculpt gate 4 "An old gate" seed 5\n', encoding="utf-8")
    ruin = tmp_path / "ruin.forge"
    words = 'asset 1 ruin "G"\npart gate static - - stone #55565A\nsculpt gate 4 "Its ruin"\nbase gate from "gate.forge" keep 0.2\n'
    ruin.write_text(words, encoding="utf-8")
    base = read(ruin).parts[0].base
    assert (base.looks, base.seed, base.keep) == ("An old gate", 5, 0.2)
    ruin.write_text(words.replace("base gate", "base door"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not draw a part named door"):
        read(ruin)


def test_a_program_can_say_only_what_differs_from_another(tmp_path):
    """A second rank of a soldier had to repeat every line of the first, and still came back with another build."""
    squire = tmp_path / "squire.forge"
    squire.write_text(WORDS + 'must body "He wears a red coat"\nlandmark body wrist 0.3 0.5 0\ndress "Red cloth"\n'
                      'phase a swing weapon 0.8 1 "hit"\nstrike a slam\n', encoding="utf-8")
    knight = tmp_path / "knight.forge"
    words = 'asset 1 knight "Old knight"\nlike "squire.forge" keep 0.15\nsculpt body 1.9 "A knight in gold plate" seed 4\nstrike a bash\n'
    knight.write_text(words, encoding="utf-8")
    first, second = read(squire), read(knight)
    body, weapon = (next(p for p in second.parts if p.id == name) for name in ("body", "weapon"))
    assert (second.asset, second.brief, second.dress, second.phases[0].strike) == ("knight", "Old knight", "Red cloth", "bash")
    # The new drawing starts from the old one, asked for in the same words, and what was said about the old one goes.
    assert (body.sculpt.looks, body.base.looks, body.base.seed, body.base.keep) == ("A knight in gold plate", "A squire in a red coat", 3, 0.15)
    assert (body.base.figure, body.base.dress) == (first.brief, "Red cloth") and not body.facts and not body.landmarks
    assert weapon == next(p for p in first.parts if p.id == "weapon")
    # The revision covers the lines, not where they came from.
    assert parse(expanded_source(second)).revision == second.revision
    # A rank of a rank would start from a drawing that has a base itself.
    king = tmp_path / "king.forge"
    king.write_text(words.replace("knight", "king").replace("squire.forge", "knight.forge"), encoding="utf-8")
    with pytest.raises(ValueError, match="has a base of its own"):
        read(king)
    knight.write_text(words + 'like "squire.forge"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected one line like"):
        read(knight)


def test_what_lies_on_the_ground_is_not_asked_to_stand():
    """Asked for a flat spike board that stands perfectly vertical, the model planted a tall pole in the middle of it."""
    row = 'asset 1 kit "Things"\npart trap static - - spikes #8C97A3\npicture trap object 1 "A spike board"'
    flat, plain = parse(row + " view above\n"), parse(row + "\n")
    assert parse(expanded_source(flat)) == flat and "view" not in plain.parts[0].picture.model_dump()
    words, _ = sculpting.prompt(flat, flat.parts[0])
    assert "vertical" not in words and "lying flat, seen from in front and a little above" in words
    assert "standing perfectly vertical" in sculpting.prompt(plain, plain.parts[0])[0]
    for wrong in (row.replace("object", "icon") + " view above\n", row + " turn 40 view above\n"):
        with pytest.raises(ValueError, match="only an object can be seen from above"):
            parse(wrong)


def test_an_object_is_cut_out_ready_to_show(tmp_path):
    """Pictures of things kept the shadow they were drawn with, and everything stood upright."""
    row = 'asset 1 kit "Things"\npart blade static - - sword #E4EEF7\npicture blade object 1 "A sword"'
    leaning = parse(row + " turn 40\n")
    assert parse(expanded_source(leaning)) == leaning and "turn" not in parse(row + "\n").parts[0].picture.model_dump()
    with pytest.raises(ValueError, match="only an object or an effect can be turned"):
        parse(row.replace("object", "icon") + " turn 40\n")
    page = Image.new("RGB", (600, 600), (30, 150, 60))
    draw = ImageDraw.Draw(page)
    draw.rectangle((290, 60, 310, 520), fill=(150, 150, 160))
    draw.ellipse((180, 505, 420, 540), fill=(18, 84, 34))  # its shadow on the ground
    draw.rectangle((290, 60, 310, 520), fill=(150, 150, 160))
    page.save(tmp_path / "raw.png")
    sculpting.cut(tmp_path / "raw.png", tmp_path, "green", ("front",), picture=parse(row + "\n").parts[0].picture)
    with Image.open(tmp_path / "front.png") as upright:
        assert upright.width < 30 and upright.height > 440
    sculpting.cut(tmp_path / "raw.png", tmp_path, "green", ("front",), picture=leaning.parts[0].picture)
    with Image.open(tmp_path / "front.png") as slanted:
        assert slanted.width == pytest.approx(461 * np.sin(np.radians(40)) + 21 * np.cos(np.radians(40)), abs=8)
        # To the right: the tip is at the top right.
        assert np.asarray(slanted)[:40, slanted.width // 2:, 3].any() and not np.asarray(slanted)[:40, :slanted.width // 2, 3].any()


def test_firelight_on_the_backdrop_does_not_become_a_disc():
    """Fire turns a green screen into olive, which no test for green finds. It has no edge, and the staff in front of it has one."""
    y, x = np.mgrid[:400, :400]
    share = np.clip(1.15 - np.hypot(x - 200, y - 140) / 110, 0, 0.6)[:, :, None]
    lit = np.uint8(np.array([30, 150, 60]) * (1 - share) + np.array([240, 120, 30]) * share)
    page = Image.fromarray(lit)
    draw = ImageDraw.Draw(page)
    draw.ellipse((180, 110, 220, 170), fill=(255, 190, 60))
    draw.rectangle((194, 160, 206, 380), fill=(70, 50, 40))
    draw.rectangle((20, 250, 120, 380), fill=(28, 26, 30))  # a dark cloak
    keyed = page.convert("RGBA")
    keyed.putalpha(Image.fromarray(np.uint8(255 * ((lit[:, :, 1].astype(int) - lit[:, :, 0] < 60) | (np.asarray(page) != lit).any(axis=2)))))
    keyed.paste((255, 255, 255, 0), (110, 300, 121, 303))  # and a nick the key cut into it
    assert (np.asarray(keyed)[:, :, 3] > 0).mean() > 0.1
    alpha = np.asarray(sculpting.without_glow(keyed, page))[:, :, 3] > 0
    assert alpha[115:165, 190:210].all() and alpha[180:375, 197:204].all()
    assert alpha[255:375, 25:105].all()
    alpha[:, :130] = False
    assert alpha.sum() < 1.25 * (np.pi * 20 * 30 + 12 * 210)


def test_sides_are_painted_over_a_picture_of_the_model(art, tmp_path, monkeypatch):
    """Neither drawing shows the sides, so they were a blur of the colours around them."""
    folder = Path(shutil.copytree(art / "body", tmp_path / "body"))
    (folder / "drawing.json").write_text(json.dumps({"backdrop": "green", "raw_sha256": "a" * 64}), encoding="utf-8")

    class Painter(FakeComfy):
        """Keeps the shape it is given and paints it plain blue-grey."""

        made: list = []

        def upload_image(self, name, data, subfolder):
            self.start = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).copy()

        def generate(self, *, workflow, destination, timeout_seconds):
            assert workflow["7"]["inputs"]["denoise"] == pytest.approx(0.6) and "side view" in workflow["4"]["inputs"]["text"]
            Painter.made.append(self.start.shape)
            self.start[(self.start != (0, 255, 0)).any(axis=2)] = (90, 100, 150)
            Image.fromarray(self.start).save(destination / "painted.png")
            return [destination / "painted.png"]

    monkeypatch.setattr(sculpting, "StudioComfyClient", Painter)
    squire, settings = program(), sculpting.resolve_settings()
    body = squire.parts[0]
    paint = lambda: sculpting.finish(squire, body, folder, settings, comfy_url=None, dry_run=False)  # noqa: E731
    paint()
    v, f, coat = embody.painted(folder)
    for turn, wanted in ((0, FRONT), (180, BACK), (90, (90, 100, 150)), (-90, (90, 100, 150))):
        seen = np.asarray(projected_paint.look(v, f, coat, turn, 300)).astype(float)
        # The middle of the trunk, whose shade is the same on every side.
        paint_there = seen[110:140, seen.shape[1] // 2 - 4:seen.shape[1] // 2 + 4, :3].reshape(-1, 3).mean(axis=0)
        assert np.abs(paint_there / np.linalg.norm(paint_there) - np.array(wanted) / np.linalg.norm(wanted)).max() < 0.12
    assert paint()["reused"] and len(Painter.made) == 1
    # A new model needs new sides.
    (folder / "mesh.glb").write_bytes((folder / "mesh.glb").read_bytes() + b"    ")
    with pytest.raises(ValueError, match="earlier model"):
        embody.painted(folder)


def test_the_inside_of_a_shield_does_not_show_its_emblem(tmp_path, monkeypatch):
    """A shield without a back of its own wore its front on both sides, so from behind its carrier seemed to hold it the wrong way round."""
    board = trimesh.creation.box((0.6, 1, 0.06)).subdivide().subdivide().subdivide()
    board.export(tmp_path / "mesh.glb")
    front = Image.new("RGBA", (300, 500), (130, 90, 50, 255))
    ImageDraw.Draw(front).ellipse((90, 190, 210, 310), fill=(200, 20, 20, 255))
    front.save(tmp_path / "front.png")
    (tmp_path / "drawing.json").write_text(json.dumps({"backdrop": "green", "raw_sha256": "a" * 64}), encoding="utf-8")

    class Painter(FakeComfy):
        asked: list = []

        def upload_image(self, name, data, subfolder):
            self.start = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).copy()

        def generate(self, *, workflow, destination, timeout_seconds):
            Painter.asked.append(workflow["4"]["inputs"]["text"])
            thing = (self.start != (0, 255, 0)).any(axis=2)
            assert np.ptp(self.start[thing] @ (1, -1, 0)) < 30  # brown all over: nothing of the red emblem
            self.start[thing] = (90, 100, 150)
            Image.fromarray(self.start).save(destination / "painted.png")
            return [destination / "painted.png"]

    monkeypatch.setattr(sculpting, "StudioComfyClient", Painter)
    settings = sculpting.resolve_settings()

    def carried(line):
        made = parse(WORDS.replace('sculpt shield 0.8 "A shield"', line))
        piece = next(p for p in made.parts if p.id == "shield")
        return made, piece, sculpting.finish(made, piece, tmp_path, settings, comfy_url=None, dry_run=False)

    made, piece, _ = carried('sculpt shield 0.8 "A board with a red emblem"')
    v, f, coat = embody.painted(tmp_path)
    middle = {}
    for turn in (0, 180):
        seen = np.asarray(projected_paint.look(v, f, coat, turn, 300)).astype(float)
        middle[turn] = seen[145:155, seen.shape[1] // 2 - 4:seen.shape[1] // 2 + 4, :3].reshape(-1, 3).mean(axis=0)
    assert middle[0].argmax() == 0 and middle[180].argmax() == 2
    assert "leather strap" in Painter.asked[0] and "emblem" not in Painter.asked[0]
    # The words of the program win, and they survive a round trip.
    made, piece, _ = carried('sculpt shield 0.8 "A board with a red emblem" back "Black iron with a chain"')
    assert "Black iron with a chain" in Painter.asked[1]
    assert parse(expanded_source(made)) == made
    # A sword has the same two sides, so nothing is painted for it.
    sword = next(p for p in made.parts if p.id == "weapon")
    assert sculpting.views(made, sword, 60) == {}


def test_a_crumb_that_floats_beside_a_pike_does_not_move_it(tmp_path):
    """The reconstruction left ten centimetres of nothing half a metre in front of a pike. Its outline, and with it the grip, moved by half of that."""
    def shaft(size, at):
        box = trimesh.creation.box(size).subdivide().subdivide()
        box.apply_translation(at)
        return box

    pike, langet, crumb = shaft((0.04, 2, 0.04), (0, 0, 0)), shaft((0.02, 0.5, 0.02), (0.05, 0.6, 0)), shaft((0.02, 0.1, 0.02), (0.05, 0.6, 0.5))
    trimesh.util.concatenate([pike, langet, crumb]).export(tmp_path / "mesh.glb")
    vertices, faces = embody._load(tmp_path / "mesh.glb")
    assert np.ptp(vertices, axis=0) == pytest.approx([0.08, 2, 0.04], abs=1e-6) and len(faces) == len(pike.faces) + len(langet.faces)


def test_a_hand_closes_on_the_shaft_and_not_on_the_middle_of_the_outline(tmp_path):
    def thing(name, *boxes):
        parts = [trimesh.creation.box(size, trimesh.transformations.translation_matrix(at)) for size, at in boxes]
        mesh = trimesh.util.concatenate([part.subdivide().subdivide().subdivide() for part in parts])
        (tmp_path / name).mkdir()
        mesh.export(tmp_path / name / "mesh.glb")
        silhouette(mesh, STEEL).save(tmp_path / name / "front.png")
        return tmp_path / name

    shaft, fist = ((0.05, 2.0, 0.05), (0, 0, 0)), 0.063
    at_hand = lambda v: v[np.abs(v[:, 1]) < 0.13][:, [0, 2]]  # noqa: E731
    # A flag behind the shaft moves the middle of the outline 20 cm back, a short second handle stands beside it.
    flag, handle = ((0.03, 0.3, 0.4), (0, 0.7, -0.2)), ((0.04, 0.3, 0.04), (-0.1, -0.4, 0))
    pike = thing("pike", shaft, flag, handle)
    before, _ = embody.painted_prop(pike, 2.0, 0.3, 0.0)
    assert np.linalg.norm(at_hand(before), axis=1).min() > 0.1
    held, coat = embody.painted_prop(pike, 2.0, 0.3, 0.0, fist=fist)
    assert np.abs(held[held[:, 1] < -0.55][:, [0, 2]].mean(axis=0)).max() < 0.02  # the foot of the shaft is under the hand
    assert coat.report["moved_into_hand_m"] == pytest.approx(0.2, abs=0.03)
    # What the hand has hold of stays where it was, to the last digit, whatever hangs beside it.
    straight = thing("straight", shaft, ((0.6, 0.2, 0.05), (0, 0.8, 0)))
    assert np.array_equal(embody.painted_prop(straight, 2.0, 0.3, 20.0)[0], embody.painted_prop(straight, 2.0, 0.3, 20.0, fist=fist)[0])
    # Nor does it matter that a hollow thing has nothing in its middle, or that shears have two grips.
    shears = thing("shears", ((0.03, 2.0, 0.03), (-0.035, 0, 0)), ((0.03, 2.0, 0.03), (0.035, 0, 0)))
    assert "moved_into_hand_m" not in embody.painted_prop(shears, 2.0, 0.3, 0.0, fist=fist)[1].report
    # A gap where the hand should close cannot be mended by moving it aside.
    broken = thing("broken", ((0.05, 0.8, 0.05), (0, 0.6, 0)), ((0.05, 0.8, 0.05), (0, -0.6, 0)))
    assert embody.painted_prop(broken, 2.0, 0.5, 0.0, fist=fist)[1].report["held"] == "nothing"


def test_a_hook_in_the_air_behind_a_shield_is_not_part_of_it(tmp_path):
    """The reconstruction left a bent rod behind a shield that no drawing shows. A strap on its back stays, and so does a stud in front of it."""
    def block(size, at):
        box = trimesh.creation.box(size).subdivide().subdivide()
        box.apply_translation(at)
        return box

    board = block((0.6, 1, 0.04), (0, 0, 0))
    strap, stud, hook = block((0.1, 0.2, 0.02), (0, 0, -0.04)), block((0.1, 0.1, 0.02), (0, 0.2, 0.09)), block((0.1, 0.1, 0.02), (0, -0.2, -0.09))
    whole = trimesh.util.concatenate([board, strap, stud, hook])
    whole.export(tmp_path / "mesh.glb")
    assert len(embody._load(tmp_path / "mesh.glb")[1]) == len(whole.faces)
    silhouette(whole, STEEL).save(tmp_path / "front.png")
    vertices, faces = embody._load(tmp_path / "mesh.glb")
    assert (vertices[:, 2].min(), vertices[:, 2].max()) == pytest.approx((-0.05, 0.1)) and len(faces) == 3 * len(board.faces)


def test_a_shield_hangs_on_the_arm_behind_it():
    """On a curved shield the deepest point of the back and the fist lie far apart, and it hung a hand's breadth beside its carrier."""
    across, along = (g.ravel() for g in np.meshgrid(np.linspace(-0.4, 0.4, 81), np.linspace(-0.4, 0.4, 81)))
    bowl = -0.9 * (across**2 + along**2)  # the rim comes back towards the carrier
    shield = np.column_stack([across, along, bowl])[across**2 + along**2 < 0.16]
    arm = np.column_stack([np.linspace(-0.3, 0.02, 60), np.zeros(60), np.full(60, 0.05)])
    gap = embody.clearance(arm, shield, 0.02)
    room = np.array([gap + shield[np.linalg.norm(shield[:, :2] - point[:2], axis=1) < 0.02, 2].min() - point[2] for point in arm])
    assert room.min() == pytest.approx(0) and gap < 0.05 - shield[:, 2].min()
    assert embody.clearance(arm + (0, 2, 0), shield, 0.02) is None


def test_dust_beside_a_lamp_does_not_widen_its_drawing():
    """A glow left specks on the backdrop. The outline grew by half, and the paint of the lamp was squeezed into its middle."""
    view = Image.new("RGBA", (300, 400), (255, 255, 255, 0))
    draw = ImageDraw.Draw(view)
    draw.rectangle((120, 0, 180, 399), fill=(90, 60, 40, 255))
    draw.rectangle((190, 100, 220, 180), fill=(60, 60, 200, 255))  # a pennant close by, longer than its gap
    for x, y in ((2, 50), (40, 90), (296, 70)):
        draw.rectangle((x, y, x + 2, y + 2), fill=(230, 230, 220, 255))
    clean = sculpting.without_dust(view)
    assert clean.size == (101, 400) and clean.getpixel((85, 140))[2] == 200


def test_round_things_wear_their_drawing_on_the_sides():
    def coat(shape):
        for _ in range(3):
            shape = shape.subdivide()
        v, f = np.asarray(shape.vertices), np.asarray(shape.faces)
        stripes = np.zeros((200, 100, 3), np.uint8)
        stripes[::20], stripes[1::20], stripes[2::20] = 255, 255, 255
        return projected_paint.look(v, f, projected_paint.paint(v, f, {0: Image.fromarray(stripes)}), 90, 200)

    # From the side a post shows the same bands as from the front. The edge of a board only has a blur of them.
    post, board = (np.asarray(coat(trimesh.creation.box((1, 2, deep))).convert("L"), float) for deep in (1, 0.1))
    middle = lambda picture: picture[20:180, picture.shape[1] // 2].std()  # noqa: E731
    assert middle(post) > 3 * middle(board)


def test_a_model_of_an_earlier_drawing_is_refused(art, tmp_path):
    folder = Path(shutil.copytree(art / "shield", tmp_path / "shield"))
    Image.open(folder / "front.png").save(folder / "geometry.png")
    made = {"worker": "w", "parameters": {"seed": 1}}
    made["recipe"] = sha256_json(["w", sha256_file(folder / "geometry.png"), made["parameters"]])
    (folder / "geometry.json").write_text(json.dumps(made), encoding="utf-8")
    embody.painted_prop(folder, 1.0, 0.5, 0.0)
    Image.new("RGB", (8, 8)).save(folder / "geometry.png")
    with pytest.raises(ValueError, match="earlier drawing"):
        embody.painted_prop(folder, 1.0, 0.5, 0.0)


def test_a_ruin_keeps_the_scale_of_its_building(tmp_path):
    gate = parse('asset 1 g "G"\nbase gate "A gate"\npart gate static - - ruin #55565A\nsculpt gate 4 "Its ruin"\n').parts[0]
    (tmp_path / "base").mkdir()
    Image.new("RGBA", (300, 400)).save(tmp_path / "base" / "front.png")
    Image.new("RGBA", (320, 250)).save(tmp_path / "front.png")
    assert embody.sized(gate, tmp_path).sculpt.size == pytest.approx(2.5)


def _half_moon():
    """A bow that lies edge on: thin from the front, with its belly towards the camera."""
    angle, n = np.linspace(-1.2, 1.2, 40), 40
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (0.05, 0.03)
    points = np.concatenate([np.column_stack([np.full(4, 0) + square[:, 1], (1 + square[:, 0]) * np.sin(a), (1 + square[:, 0]) * np.cos(a)]) for a in angle])
    side = [[4 * i + j, 4 * i + (j + 1) % 4, 4 * i + 4 + j] for i in range(n - 1) for j in range(4)]
    side += [[4 * i + (j + 1) % 4, 4 * i + 4 + (j + 1) % 4, 4 * i + 4 + j] for i in range(n - 1) for j in range(4)]
    bow = trimesh.Trimesh(points, [*side, [0, 2, 1], [0, 3, 2], [4 * n - 4, 4 * n - 3, 4 * n - 2], [4 * n - 4, 4 * n - 2, 4 * n - 1]], process=False)
    bow.fix_normals()
    return bow


def test_a_bow_that_came_back_edge_on_is_turned(tmp_path):
    """Every seed made the same good bow, seen from its edge, and four of them were thrown away."""
    bow = _half_moon()
    v, f = np.asarray(bow.vertices, float), np.asarray(bow.faces)
    plain = projected_paint.Coat(np.arange(len(v)), f, np.full((len(v), 2), 0.5), Image.new("RGB", (8, 8), (130, 90, 50)), {})
    drawing = projected_paint.look(v, f, plain, 40, 500)
    bow.export(tmp_path / "mesh.glb")
    assert projected_paint.outline_fit(v, f, drawing) < projected_paint.FITS

    report = sculpting._upright(tmp_path / "mesh.glb", drawing)

    assert report["turned"] == 90 and report["outline_fit"] > 0.85
    assert report["drawn_from"][0] == pytest.approx(40 - 90, abs=8)
    turned, faces = embody._load(tmp_path / "mesh.glb")
    wide, _, deep = np.ptp(turned, axis=0)
    assert wide > 4 * deep
    # The paint finds the drawing where it was made from.
    coat = projected_paint.paint(turned, faces, {0: drawing}, front=tuple(report["drawn_from"]))
    assert coat.report["front_overlap"] > 0.85


def test_a_model_that_shows_something_else_is_made_again(tmp_path, monkeypatch):
    """A thin stick came back for a broad blade. The run stopped much later, while it was painted, and nothing tried another seed."""
    piece, settings = next(p for p in program().parts if p.id == "weapon"), sculpting.resolve_settings()
    folder, asked = tmp_path / "weapon", []
    folder.mkdir()
    Image.new("RGBA", (300, 500), (130, 90, 50, 255)).save(folder / "front.png")
    Image.new("RGB", (8, 8)).save(folder / "geometry.png")

    def modelled(turned_until):
        def made(tasks, root, settings, *, comfy_url, dry_run):
            kept = sculpting._modelled(piece, folder, settings, dry_run=False)
            if "job" not in kept:
                return {folder: kept}, {}
            seed = kept["job"]["parameters"]["seed"]
            asked.append(seed)
            trimesh.creation.box((0.03, 1, 0.03) if len(asked) <= turned_until else (0.6, 1, 0.03)).export(folder / "mesh.glb")
            report = {k: kept["job"][k] for k in ("worker", "recipe", "parameters", "misfits")} | {"mesh_sha256": sha256_file(folder / "mesh.glb")}
            (folder / "geometry.json").write_text(json.dumps(report), encoding="utf-8")
            return {folder: report}, {}
        return made

    monkeypatch.setattr(sculpting, "_model", modelled(1))
    model = lambda: sculpting.model(program(), [piece], tmp_path, settings, comfy_url=None, dry_run=False)  # noqa: E731
    model()
    first = piece.sculpt.seed
    assert asked == [first, first + 101]
    report = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
    assert report["outline_fit"] > 0.95 and [(m["seed"], m["outline_fit"] < 0.2) for m in report["misfits"]] == [(first, True)]
    # The next run knows which seed it was.
    assert model()["weapon"]["reused"] and len(asked) == 2
    # A model kept from before anybody judged is judged as well.
    del report["misfits"], report["outline_fit"]
    trimesh.creation.box((0.03, 1, 0.03)).export(folder / "mesh.glb")
    report |= {"mesh_sha256": sha256_file(folder / "mesh.glb"), "parameters": {**report["parameters"], "seed": first}}
    report["recipe"] = sha256_json([report["worker"], sha256_file(folder / "geometry.png"), report["parameters"]])
    (folder / "geometry.json").write_text(json.dumps(report), encoding="utf-8")
    model()
    assert asked == [first, first + 101, first + 101]
    # Another drawing starts from the first seed again, and a model that never fits ends the search.
    Image.new("RGB", (9, 9)).save(folder / "geometry.png")
    asked.clear()
    monkeypatch.setattr(sculpting, "_model", modelled(99))
    model()
    assert asked == [first + 101 * step for step in range(settings.get("sculpt.redraws") + 1)]
    assert model()["weapon"]["reused"]


def test_the_parts_of_several_programs_are_modelled_in_one_session(tmp_path, monkeypatch):
    """Loading the shape model took 45 of the 164 seconds of a figure, once for every figure. One that fails holds up no other."""
    sessions, stages = [], []

    def drawn_or_finished(made, out, *, stop_after, comfy_url):
        stages.append((stop_after, out.name))
        if out.name == "undrawn":
            raise ValueError("no drawing")
        for piece in made.parts:
            (out / piece.id).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), hash(out.name) % 0xFFFFFF).save(out / piece.id / "geometry.png")

    class Session:
        def __init__(self, manager, *_, **__):
            assert manager.root == tmp_path.resolve() if hasattr(manager, "root") else True

        def execute_all(self, requests, *, timeout_seconds):
            sessions.append([request.job_id for request in requests])
            assert len({request.run_id for request in requests}) == 1 and len(set(sessions[-1])) == len(requests)
            return [ValueError("out of memory") if "broken" in request.output_directory else request for request in requests]

    monkeypatch.setattr(sculpting, "sculpt", drawn_or_finished)
    monkeypatch.setattr(sculpting, "SubprocessWorkerAdapter", Session)
    monkeypatch.setattr(sculpting, "_make_room", lambda *_: None)
    monkeypatch.setattr(sculpting, "worker_binding", lambda *_: type("Bound", (), {"command_prefix": [], "environment": {}}))
    monkeypatch.setattr(sculpting, "_keep", lambda *_: {"outline_fit": 1.0})
    failed = sculpting.sculpt_together([(program(), tmp_path / name) for name in ("knight", "undrawn", "broken", "guard")], tmp_path)
    solid = sum(1 for piece in program().parts if piece.sculpt)
    assert [len(session) for session in sessions] == [3 * solid]
    assert set(failed) == {"undrawn", "broken"} and failed["undrawn"] == "no drawing" and "out of memory" in failed["broken"]
    assert stages == [("drawing", name) for name in ("knight", "undrawn", "broken", "guard")] + [("geometry", "knight"), ("geometry", "guard")]


def test_geometry_refuses_a_worker_that_is_not_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(sculpting, "StudioComfyClient", FakeComfy)
    manifests = sculpting.load_manifests()
    held = manifests["triposg.1.5b"].model_copy(update={"lifecycle": "blocked"})
    monkeypatch.setattr(sculpting, "load_manifests", lambda: {**manifests, "triposg.1.5b": held})
    with pytest.raises(ValueError, match="not ready or its licence is blocked"):
        sculpting.sculpt(program(), tmp_path, parts=["body"])


def test_texture_survives_encoding(art):
    data, _ = embody.preview(program(("idle", "body", 1.0, None)), art)
    doc, blob = _unpack_glb(data)
    view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    with Image.open(io.BytesIO(bytes(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]))) as image:
        assert image.size[0] > 256 and doc["images"][0]["mimeType"] == "image/png"


def test_grip_inspects_the_mesh_and_the_other_hand(art):
    from text2model_forge.asset_language.sprite_audit import grips

    data, report = embody.preview(program(("swing", "weapon", 0.8, "slash")), art)
    result, = grips(data, report)
    assert result["slot"] == "weapon" and result["samples"] > 1
    assert result["max_vertex_distance_m"] < report["joints"]["height"] * embody.FIST
    assert result["surface_m"] <= result["max_vertex_distance_m"] and abs(result["winding"]) > 0.9
    assert result["other_hand_min_m"] > 0 and result["origin_drift_m"] < 1e-5
    doc, blob = _unpack_glb(data)
    prop = next(node for node in doc["nodes"] if node["name"] == "weapon")
    prop["translation"][0] += 2
    from text2model_forge.asset_language.timing import _pack_glb

    displaced, = grips(_pack_glb(doc, blob), report)
    assert displaced["max_vertex_distance_m"] > 0.5
    assert displaced["surface_m"] > 0.5 and abs(displaced["winding"]) < 0.1
