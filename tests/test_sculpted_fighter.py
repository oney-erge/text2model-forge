"""A fighter whose body and equipment come from pictures, tested on a body made of capsules."""

from __future__ import annotations

import io

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from text2model_forge.asset_language import embody, projected_paint, sculpting
from text2model_forge.asset_language.combat import CONTACT, STRIKES
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import expanded_source, parse, parse_patch, read
from text2model_forge.asset_language.timing import _accessor, _unpack_glb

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


def person():
    """One surface, 1.8 m tall, in an A-pose. Joints are known exactly."""
    limbs = [((0, 0.95, 0), (0, 1.38, 0), 0.19), ((0, 1.4, 0), (0, 1.55, 0), 0.07), ((0, 1.66, 0), (0, 1.68, 0), 0.12)]
    for s in (-1, 1):
        side = np.array([s, 1, 1])
        limbs += [(SHOULDER * side, WRIST * side, 0.055), (WRIST * side, (0.68 * s, 0.76, 0), 0.075),
                  ((0.11 * s, 0.9, 0), ANKLE * side, 0.085), ((0.24 * s, 0.07, 0), (0.24 * s, 0.07, 0.17), 0.07)]
    # Join the limbs the way a reconstruction does: one skin around their union.
    size, low = 0.02, np.array([-0.84, -0.06, -0.3])
    grid = np.zeros([86, 97, 34], bool)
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
        fist = s * place[:, 0] > 0.66
        lead = owner[fist][np.arange(fist.sum()), weights[fist].argmax(axis=1)]
        assert (lead == joints.index("hand_" + side)).mean() > 0.95


def test_sculpted_parts_need_words_for_everything_that_is_held(art):
    bare = WORDS.replace('sculpt shield 0.8 "A shield"\n', "")
    with pytest.raises(ValueError, match="sculpt line for shield"):
        embody.preview(parse(bare), art)


def test_each_side_reads_its_own_drawing(art):
    v, f = embody._load(art / "body" / "mesh.glb")
    with Image.open(art / "body" / "front.png") as front, Image.open(art / "body" / "back.png") as back:
        coat = projected_paint.paint(v, f, front, back)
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
    (tmp_path / "style.forge").write_text('include "other.forge"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="shared lines only"):
        read(path)


def test_backdrop_seen_through_a_fist_is_painted_over():
    view = Image.new("RGBA", (200, 300), (70, 120, 60, 255))
    draw = ImageDraw.Draw(view)
    draw.ellipse((90, 140, 99, 149), fill=(205, 145, 212, 255))  # washed-out magenta
    draw.rectangle((20, 200, 180, 280), fill=(60, 20, 45, 255))  # dark plum cloth of a similar hue
    closed = np.asarray(sculpting.close_gaps(view, "magenta"))
    assert np.abs(closed[145, 95, :3].astype(int) - (70, 120, 60)).max() < 3
    assert np.array_equal(closed[200:281, 20:181], np.asarray(view)[200:281, 20:181])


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


class FakeComfy:
    calls: list = []

    def __init__(self, *_, **__):
        pass

    def generate(self, *, workflow, destination, timeout_seconds):
        FakeComfy.calls.append(workflow)
        destination.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (900, 600), (0, 255, 0))
        draw = ImageDraw.Draw(image)
        for x in (100, 560):
            draw.rectangle((x, 60, x + 200, 540), fill=(190, 60, 60))
        image.save(destination / "drawing.png")
        return [destination / "drawing.png"]


def test_drawings_are_reused_until_their_words_change(tmp_path, monkeypatch):
    monkeypatch.setattr(sculpting, "StudioComfyClient", FakeComfy)
    FakeComfy.calls = []
    squire = program()
    report = sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing")
    assert "Plain painted shapes" in report["parts"]["body"]["drawing"]["prompt"] and len(FakeComfy.calls) == 1
    assert (tmp_path / "body" / "front.png").is_file() and (tmp_path / "body" / "back.png").is_file()
    assert sculpting.sculpt(squire, tmp_path, parts=["body"], stop_after="drawing")["parts"]["body"]["drawing"]["reused"]
    assert len(FakeComfy.calls) == 1
    # New words draw again. A dry run and a list of tries never touch the chosen picture.
    other = parse(expanded_source(squire).replace("red coat", "brown coat"))
    assert sculpting.sculpt(other, tmp_path, parts=["body"], dry_run=True)["parts"]["body"]["drawing"]["status"] == "dry_run"
    before = (tmp_path / "body" / "front.png").read_bytes()
    tries = sculpting.sculpt(other, tmp_path, parts=["body"], tries=2)["parts"]["body"]["tries"]
    assert list(tries) == ["3", "4"] and len(FakeComfy.calls) == 3
    assert (tmp_path / "body" / "front.png").read_bytes() == before
    with pytest.raises(ValueError, match="no sculpt or picture line for head"):
        sculpting.sculpt(squire, tmp_path, parts=["head"])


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
