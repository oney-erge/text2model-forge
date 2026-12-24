"""Generators that make the surface together with the shape: color, gloss and metal, all the way round."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from test_sculpted_fighter import person, silhouette

from text2model_forge.asset_language import embody, models, sculpting
from text2model_forge.asset_language.syntax import parse
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _read, _unpack_glb
from text2model_forge.settings import resolve_settings

SKIN, STEEL = (180, 120, 90), (90, 110, 160)
WORDS = """asset 1 squire "Young squire"
part body skin - - plate #2F62C9
sculpt body 1.8 "A squire"
part head skin body neck visor #8FA7C4
part weapon rigid_held body hand_right sword #E4EEF7
sculpt weapon 1.2 "A sword" grip 0.15
phase swing swing weapon 0.9 1 "cuts"
model 200000 texture 512
"""


def carved(mesh, path: Path, colours=(SKIN, STEEL), gloss=(0.25, 0.75)):
    """The mesh the way TRELLIS.2 writes one: the left half of its picture for the front and the right half for the back, both
    cut into tiles that share no point, with the roughness and the metal of each half."""
    centre, size = mesh.triangles_center, np.ptp(mesh.vertices, axis=0)
    behind = mesh.face_normals[:, 2] < 0
    _, tile = np.unique(np.column_stack([np.floor(centre / 0.12), behind]).astype(int), axis=0, return_inverse=True)
    pairs, back = np.unique(np.column_stack([mesh.faces.ravel(), np.repeat(tile.ravel(), 3)]), axis=0, return_inverse=True)
    half = np.zeros(len(pairs))
    half[back.ravel()] = np.repeat(behind, 3)
    points = mesh.vertices[pairs[:, 0]]
    flat = (points - mesh.vertices.min(axis=0)) / size
    uv = np.column_stack([(0.04 + 0.92 * flat[:, 0] + half) / 2, 0.04 + 0.92 * flat[:, 1]])
    paint, shine = np.zeros((256, 512, 3), np.uint8), np.zeros((256, 512, 3), np.uint8)
    paint[:, :256], paint[:, 256:] = colours
    shine[:, :256, 1], shine[:, 256:, 1], shine[:, 256:, 2] = round(255 * gloss[0]), round(255 * gloss[1]), 255
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(paint).convert("RGBA"), metallicRoughnessTexture=Image.fromarray(shine),
                                                   metallicFactor=1.0, roughnessFactor=1.0, alphaMode="OPAQUE")
    trimesh.Trimesh(points, back.reshape(-1, 3), process=False, visual=trimesh.visual.TextureVisuals(uv=uv, material=material)).export(path)


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    root, blade = tmp_path_factory.mktemp("own"), trimesh.creation.box((0.12, 1.0, 0.05))
    for _ in range(4):
        blade = blade.subdivide()
    for name, mesh in {"body": person(), "weapon": blade}.items():
        (root / name).mkdir()
        carved(mesh, root / name / "mesh.glb")
        # The drawing has another color, so it shows if the paint came from there.
        silhouette(mesh, (0, 255, 0)).save(root / name / "front.png")
    return root


@pytest.fixture(scope="module")
def squire(art):
    program = parse(WORDS)
    return program, *embody.preview(program, art)


def _figure(doc, blob):
    mesh = next(m for m in doc["meshes"] if m["name"] == "figure")
    has = mesh["primitives"][0]
    return {name: _array(doc, blob, index, {"POSITION": 3, "NORMAL": 3, "TEXCOORD_0": 2}.get(name, 4)) for name, index in has["attributes"].items()}, doc["materials"][has["material"]]


def test_a_surface_in_many_pieces_is_one_body(art):
    """Cut along its picture, no piece is larger than a crumb of the whole. All of it has to stay."""
    whole, (vertices, faces, own) = person(), embody._made(art / "body/mesh.glb")
    assert len(faces) == len(whole.faces) and own.uv.shape == (len(faces), 3, 2)
    assert embody._joined(len(vertices), faces).max() == embody._joined(len(whole.vertices), whole.faces).max() and len(vertices) == len(whole.vertices)


def test_crumbs_in_the_air_are_still_left_out(tmp_path):
    body, crumb = person(), trimesh.creation.icosphere(1, 0.02)
    crumb.apply_translation((0, 2.4, 0))
    carved(trimesh.util.concatenate([body, crumb]), tmp_path / "mesh.glb")
    assert len(embody._made(tmp_path / "mesh.glb")[1]) == len(body.faces)


def test_paint_and_gloss_come_from_the_model_and_not_from_the_drawing(squire):
    _, data, report = squire
    doc, blob = _unpack_glb(data)
    has, material = _figure(doc, blob)
    assert report["paint"]["own_surface"] and {"baseColorTexture", "metallicRoughnessTexture"} <= material["pbrMetallicRoughness"].keys()
    paint, moved = models._look(doc, blob, material)
    u, v = has["TEXCOORD_0"].T
    seen = paint[(v * paint.shape[0]).astype(int), (u * paint.shape[1]).astype(int)] * 255
    ahead, behind = has["NORMAL"][:, 2] > 0.7, has["NORMAL"][:, 2] < -0.7
    assert np.allclose(seen[ahead], SKIN, atol=2) and np.allclose(seen[behind], STEEL, atol=2) and not moved


def test_nothing_tears_where_the_picture_is_cut(squire):
    """Points that lie together have the same bones, or a gap opens when the arm swings."""
    _, data, report = squire
    has, _ = _figure(*_unpack_glb(data))
    full = np.zeros((len(has["POSITION"]), len(embody.BONES)))
    np.add.at(full, (np.arange(len(full))[:, None], has["JOINTS_0"].astype(int)), has["WEIGHTS_0"])
    _, same = np.unique(np.round(has["POSITION"], 6), axis=0, return_inverse=True)
    first = np.zeros(same.max() + 1, int)
    first[same.ravel()] = np.arange(len(full))
    assert len(first) < len(full) and np.abs(full - full[first[same.ravel()]]).max() < 1e-5
    assert report["binding"]["stand_in_triangles"] > 1000


def test_bones_are_those_of_a_plain_surface(art, tmp_path):
    """The stand-in finds the same bones as the solver finds on the shape itself."""
    whole = person()
    whole.export(tmp_path / "mesh.glb")
    program = parse(WORDS)
    plain, plain_faces = embody._load(tmp_path / "mesh.glb")
    v, joints = embody.measure(plain, plain_faces, 1.8)
    scene = embody.Scene(program, {})
    bind = embody._skeleton(scene, joints, embody.build_for(joints, embody.folk.PLATE))
    straight, _, own = embody._made(art / "body/mesh.glb")
    v2, joints2 = embody.measure(straight, embody._made(art / "body/mesh.glb")[1], 1.8)
    assert np.allclose(joints.wrist, joints2.wrist, atol=0.01)

    def solve(points, triangles):
        return embody._weights(points, triangles, joints, bind)

    def main(order, weights):
        return order[np.arange(len(order)), weights.argmax(axis=1)]

    one, two = main(*embody.bound(solve, v, plain_faces, None)[:2]), main(*embody.bound(solve, v, plain_faces, own)[:2])
    assert (one == two).mean() > 0.93


def test_a_cut_back_keeps_its_place_on_the_picture(art):
    """`deep` cuts a building off behind. What is left has the paint it had."""
    whole, faces, _ = embody._made(art / "body/mesh.glb")
    vertices, few, coat = embody._part(art / "body", None, 0.1)
    assert 0 < len(few) < len(faces) and vertices[:, 2].min() > whole[:, 2].min() + 0.01
    x = (vertices[coat.source][:, 0] - whole[:, 0].min()) / np.ptp(whole[:, 0])
    u = coat.uv[:, 0] * 2
    assert np.allclose(np.where(u > 1, u - 1, u), 0.04 + 0.92 * x, atol=0.01)


def test_a_model_may_keep_all_of_its_detail(squire, tmp_path):
    """An engine that thins out triangles itself wants all of them. Then there is nothing to do for Blender."""
    program, data, report = squire
    made = models.models(program, data, report, tmp_path / "out", blender=Path("there is none"))
    level = made["models"][0]["levels"][0]
    assert level["triangles"] == made["models"][0]["full_triangles"] and level["outline"] == 1.0 and level["paint"] == 0.0
    doc, blob = _unpack_glb((tmp_path / "out/squire.glb").read_bytes())
    _, material = _figure(doc, blob)
    assert "metallicRoughnessTexture" in material["pbrMetallicRoughness"] and _read((tmp_path / "out/squire.glb").read_bytes(), "swing")


def test_blender_bakes_the_gloss_too(squire, tmp_path):
    found = os.environ.get("TEXT2MODEL_TEST_BLENDER")
    if not found or not shutil.which(found):
        pytest.skip("set TEXT2MODEL_TEST_BLENDER to run real Blender tests")
    _, data, report = squire
    program = parse(WORDS.replace("model 200000", "model 6000"))
    models.models(program, data, report, tmp_path / "out", blender=Path(found))
    doc, blob = _unpack_glb((tmp_path / "out/squire.glb").read_bytes())
    has, material = _figure(doc, blob)
    entry = {"pbrMetallicRoughness": {"baseColorTexture": material["pbrMetallicRoughness"]["metallicRoughnessTexture"]}}
    shine, _ = models._look(doc, blob, entry)
    u, v = has["TEXCOORD_0"].T
    seen = shine[(v * shine.shape[0]).astype(int).clip(0, shine.shape[0] - 1), (u * shine.shape[1]).astype(int).clip(0, shine.shape[1] - 1)]
    ahead, behind = has["NORMAL"][:, 2] > 0.9, has["NORMAL"][:, 2] < -0.9
    # Numbers and not colors: a quarter stays a quarter.
    assert np.allclose(np.median(seen[ahead], axis=0), (0, 0.25, 0), atol=0.02) and np.allclose(np.median(seen[behind], axis=0), (0, 0.75, 1), atol=0.02)


def test_each_worker_is_asked_in_its_own_words():
    settings = resolve_settings()
    plain, own = (sculpting._asked(worker, "body", settings) for worker in ("triposg.1.5b", "trellis2.4b"))
    assert plain["decimation_target"] == 120000 and "texture_size" not in plain
    assert own == {"decimation_target": 1000000, "texture_size": 4096, "pipeline_type": "1536_cascade"}
    assert settings.get("sculpt.geometry") == "triposg.1.5b"


def test_nothing_is_painted_over_a_surface_of_its_own(art, tmp_path):
    folder = tmp_path / "body"
    shutil.copytree(art / "body", folder)
    assert sculpting._paints(folder / "mesh.glb")
    (folder / "geometry.json").write_text(json.dumps({"own_surface": True}), encoding="utf-8")
    (folder / "left.png").write_bytes(b"of an earlier model")
    program = parse(WORDS)
    done = sculpting.finish(program, program.parts[0], folder, resolve_settings(), comfy_url="http://127.0.0.1:1", dry_run=False)
    assert done["status"] == "the model has its own surface" and not (folder / "left.png").exists()
    person().export(tmp_path / "plain.glb")
    assert not sculpting._paints(tmp_path / "plain.glb")
