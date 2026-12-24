"""Scans from open libraries. The libraries are replaced by a small one with the same answers, so nothing here goes online."""

import hashlib
import io
import json
import zipfile
from functools import partial

import httpx
import numpy as np
import pytest
from PIL import Image

from text2model_forge.asset_language import library
from text2model_forge.asset_language.gltf_parts import store
from text2model_forge.asset_language.syntax import parse
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.settings import resolve_settings


def picture(colour, kind="JPEG", mode="RGB"):
    data = io.BytesIO()
    Image.new(mode, (16, 16), colour).save(data, kind)
    return data.getvalue()


def stones() -> tuple[dict, bytes]:
    """Two stones beside each other as one library file has them: a thing two metres high, once turned over by its node, and a lighter copy of it."""
    corners = np.array([(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1), (0, 2, 0)], float)
    faces = np.array([(0, 1, 2), (0, 2, 3), (1, 0, 4), (2, 1, 4), (3, 2, 4), (0, 3, 4)])
    doc, blob = {"asset": {"version": "2.0"}, "accessors": [], "bufferViews": []}, bytearray()
    normals = corners - corners.mean(axis=0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    has = {"POSITION": store(doc, blob, corners, "VEC3"), "NORMAL": store(doc, blob, normals, "VEC3"), "TEXCOORD_0": store(doc, blob, corners[:, [0, 2]], "VEC2"), "COLOR_0": store(doc, blob, normals, "VEC3")}
    doc |= {
        "meshes": [{"primitives": [{"attributes": has, "indices": store(doc, blob, faces.ravel(), "SCALAR", component=5125), "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}}, "normalTexture": {"index": 2}}],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}], "images": [{"uri": f"textures/stone_{name}_1k.jpg"} for name in ("diff", "arm", "nor_gl")],
        "nodes": [{"name": "left", "mesh": 0, "translation": [5, 1, 0]}, {"name": "right", "mesh": 0, "translation": [9, 0, 0], "scale": [1, -1, 1]}, {"name": "left_LOD1", "mesh": 0}],
        "scenes": [{"nodes": [0, 1, 2]}], "buffers": [{"uri": "stones.bin", "byteLength": len(blob)}]}
    return doc, bytes(blob)


@pytest.fixture
def shelf(monkeypatch, tmp_path):
    """Both libraries with a surface each, and one object. `shelf.asked` lists what was fetched, `shelf.files` is what they hand out."""
    doc, blob = stones()
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as bundle:
        for name, data in {"Moss001_1K-JPG_Color.jpg": picture((60, 90, 30)), "Moss001_1K-JPG_NormalGL.jpg": picture((128, 128, 255)), "Moss001_1K-JPG_NormalDX.jpg": picture((1, 2, 3)),
                           "Moss001_1K-JPG_Roughness.jpg": picture(200, mode="L"), "../../escaped_Color.txt": b"no"}.items():
            bundle.writestr(name, data)
    files = {
        "/mud_diff.jpg": picture((90, 70, 50)), "/mud_nor.jpg": picture((128, 128, 255)), "/mud_arm.jpg": picture((250, 180, 0)), "/mud_disp.png": picture(100, "PNG", "L"),
        "/stones.gltf": json.dumps(doc).encode(), "/stones.bin": blob, "/diff.jpg": picture((120, 110, 100)), "/arm.jpg": picture((255, 200, 0)), "/nor.jpg": picture((128, 128, 255)),
        "/get": packed.getvalue(),
    }

    def entry(name, **more):
        return {"url": f"https://dl.polyhaven.org{name}", "size": len(files[name]), "md5": hashlib.md5(files[name]).hexdigest(), **more}

    answers = {
        "/info/mud": {"type": 1, "name": "Mud", "authors": {"Ann": "All"}, "dimensions": [1300, 1300], "files_hash": "v1"},
        "/files/mud": {"Diffuse": {"1k": {"jpg": entry("/mud_diff.jpg")}, "2k": {"jpg": entry("/mud_diff.jpg", size=9 ** 9)}}, "nor_gl": {"1k": {"jpg": entry("/mud_nor.jpg")}},
                       "arm": {"1k": {"jpg": entry("/mud_arm.jpg")}}, "Displacement": {"1k": {"png": entry("/mud_disp.png")}}},
        "/info/stones": {"type": 2, "name": "Stones", "authors": {"Bo": "All"}, "files_hash": "v1"},
        "/files/stones": {"gltf": {"1k": {"gltf": entry("/stones.gltf", include={"stones.bin": entry("/stones.bin"), **{f"textures/stone_{role}_1k.jpg": entry(f"/{file}.jpg") for role, file in (("diff", "diff"), ("arm", "arm"), ("nor_gl", "nor"))}})}}},
        "/assets": {"mud": {"name": "Mud", "tags": ["wet", "brown"], "download_count": 5}, "dry_mud": {"name": "Dry mud", "tags": ["brown"], "download_count": 50}, "sand": {"name": "Sand", "tags": [], "download_count": 99}},
        "/api/v2/full_json": {"foundAssets": [{"assetId": "Moss001", "displayName": "Moss 001", "releaseDate": "2020", "tags": ["wet", "mud"], "downloadCount": 7, "downloadFolders": {"default": {"downloadFiletypeCategories": {"zip": {"downloads": [
            {"attribute": "1K-JPG", "fileName": "Moss001_1K-JPG.zip", "downloadLink": "https://ambientcg.com/get", "size": len(files["/get"])}]}}}}}]},
    }
    asked = []

    def serve(request):
        path = request.url.path
        asked.append(f"{request.url.host}{path}")
        if path in answers:
            return httpx.Response(200, json=answers[path])
        if path == "/get" and request.url.host == "ambientcg.com":
            return httpx.Response(302, headers={"Location": f"https://{shelf.sent_to}/get"})
        return httpx.Response(200, content=files[path]) if path in files else httpx.Response(404)

    shelf = type("Shelf", (), {"asked": asked, "files": files, "answers": answers, "sent_to": "acg-download.struffelproductions.com", "folder": tmp_path / "kept",
                               "settings": resolve_settings(run_overrides={"library": {"folder": str(tmp_path / "kept"), "resolution": "1k", "sky_resolution": "1k"}})})
    monkeypatch.setattr(library.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(serve)))
    monkeypatch.setattr("text2model_forge.model_installer.time.sleep", lambda _: None)
    return shelf


def part(line):
    return next(p for p in parse(f'asset 1 place "A place"\npart thing static - - rock #777777\nscan thing {line}\n').parts if p.scan)


def test_a_surface_arrives_in_one_form_whoever_made_it(shelf, tmp_path):
    mud = library.bring(part('surface "polyhaven:mud"'), tmp_path / "mud", shelf.settings)
    assert mud["files"] == {"color": "color.jpg", "normal": "normal.jpg", "orm": "orm.jpg", "height": "height.png"} and (mud["metres"], mud["authors"], mud["licence"]) == (1.3, ["Ann"], "CC0-1.0")
    # A picture that is already as it should be is not compressed a second time.
    assert (tmp_path / "mud/color.jpg").read_bytes() == shelf.files["/mud_diff.jpg"] and (tmp_path / "mud/orm.jpg").read_bytes() == shelf.files["/mud_arm.jpg"]
    moss = library.bring(part('surface "ambientcg:Moss001" size 2'), tmp_path / "moss", shelf.settings)
    assert set(moss["files"]) == {"color", "normal", "orm"} and moss["metres"] == 2.0
    with Image.open(tmp_path / "moss/orm.jpg") as image:
        # No shadow was given, so none is there, and nothing says metal.
        assert np.allclose(np.asarray(image).mean(axis=(0, 1)), (255, 200, 0), atol=3)
    with Image.open(tmp_path / "moss/normal.jpg") as image:
        assert np.asarray(image)[0, 0, 2] > 200  # the one whose green points up, not the other
    assert not list(tmp_path.rglob("escaped*"))


def test_a_scan_is_fetched_once_for_all_programs(shelf, tmp_path):
    thing = part('surface "polyhaven:mud"')
    assert library.bring(thing, tmp_path / "a", shelf.settings, dry_run=True)["status"] == "dry_run" and not shelf.asked
    library.bring(thing, tmp_path / "a", shelf.settings)
    asked = len(shelf.asked)
    assert library.bring(thing, tmp_path / "a", shelf.settings)["reused"] and library.bring(thing, tmp_path / "b", shelf.settings)["metres"] == 1.3
    assert len(shelf.asked) == asked
    # A kept file that somebody changed is not what the library gave out.
    kept = next(shelf.folder.rglob("mud_diff.jpg"))
    kept.write_bytes(picture((255, 0, 0)))
    library.bring(thing, tmp_path / "c", shelf.settings)
    assert len(shelf.asked) > asked and (tmp_path / "c/color.jpg").read_bytes() == shelf.files["/mud_diff.jpg"]


def test_an_object_stands_alone_on_the_ground_with_its_own_paint(shelf, tmp_path):
    with pytest.raises(ValueError, match="holds 2 things. Say which one with piece 1 to piece 2: left, right"):
        library.bring(part('object "polyhaven:stones"'), tmp_path / "x", shelf.settings)
    with pytest.raises(ValueError, match="there is no piece 3"):
        library.bring(part('object "polyhaven:stones" piece 3'), tmp_path / "x", shelf.settings)
    for piece in (1, 2):
        made = library.bring(part(f'object "polyhaven:stones" size 3 piece {piece}'), tmp_path / str(piece), shelf.settings)
        assert made["box"] == [3.0, 3.0, 3.0] and made["triangles"] == 6
        doc, blob = library.thing(tmp_path / str(piece))
        primitive = doc["meshes"][0]["primitives"][0]
        points, normals = (_array(doc, blob, primitive["attributes"][name], 3) for name in ("POSITION", "NORMAL"))
        corner = points[_array(doc, blob, primitive["indices"], 1).reshape(-1, 3)]
        assert points[:, 1].min() == pytest.approx(0) and np.abs(points[:, [0, 2]]).max() == pytest.approx(1.5)
        # The second one is mirrored by its node. Its triangles still show their outer side.
        out = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        assert np.einsum("ij,ij->i", out, corner.mean(axis=1) - points.mean(axis=0)).min() > 0 and np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
        # The shadow in the pores is in the red of the map of its gloss, and a tint of points would darken the paint.
        assert doc["materials"][0]["occlusionTexture"] == {"index": 1} and len(doc["images"]) == 3 and set(primitive["attributes"]) == {"POSITION", "NORMAL", "TEXCOORD_0"}


def test_a_leaf_is_cut_out_by_its_mask(shelf, tmp_path):
    """The model of the library names a picture without holes, and the mask lies beside it."""
    holes = np.zeros((16, 16), np.uint16)
    holes[:, 8:] = 65535
    data = io.BytesIO()
    Image.fromarray(holes).save(data, "PNG")
    shelf.files["/stone_alpha_1k.png"] = data.getvalue()
    shelf.files["/other_alpha_1k.png"] = b"never asked for"
    shelf.answers["/files/stones"] |= {name: {"1k": {"png": {"url": f"https://dl.polyhaven.org/{file}_alpha_1k.png", "size": len(shelf.files[f"/{file}_alpha_1k.png"])}}} for name, file in (("Alpha", "stone"), ("other", "other"))}
    library.bring(part('object "polyhaven:stones" piece 1'), tmp_path / "leaf", shelf.settings)
    doc, blob = library.thing(tmp_path / "leaf")
    material = doc["materials"][0]
    assert (material["alphaMode"], material["alphaCutoff"]) == ("MASK", 0.5) and not [name for name in shelf.asked if "other_alpha" in name]
    image = doc["images"][doc["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    with Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]])) as leaf:
        pixels = np.asarray(leaf)
    assert image["mimeType"] == "image/png" and (pixels[:, :8, 3] == 0).all() and (pixels[:, 8:, 3] == 255).all() and abs(int(pixels[0, 0, 0]) - 120) < 4


def test_what_does_not_fit_is_refused_with_a_reason(shelf, tmp_path):
    def reason(line, **settings):
        chosen = resolve_settings(run_overrides={"library": {"folder": str(tmp_path / "other"), "resolution": "1k", **settings}})
        with pytest.raises(ValueError) as refused:
            library.bring(part(line), tmp_path / "x", chosen)
        assert not (tmp_path / "x/scan.json").exists()
        return str(refused.value)

    assert "does not say how wide Moss001 is" in reason('surface "ambientcg:Moss001"')
    assert "mud is surface, not object" in reason('object "polyhaven:mud"')
    assert "nothing of that name" in reason('surface "polyhaven:mist"')
    assert "there is no library shop" in reason('surface "shop:mud"')
    assert "ambientCG has no sky" in reason('sky "ambientcg:Moss001"')
    shelf.asked.clear()
    assert "more than library.largest_mb" in reason('surface "polyhaven:mud"', resolution="2k") and not [name for name in shelf.asked if "dl." in name]
    shelf.files["/mud_arm.jpg"] = shelf.files["/mud_arm.jpg"][:-1] + b"!"
    assert "does not match its pinned MD5" in reason('surface "polyhaven:mud"') and not list((tmp_path / "other").rglob("mud_arm*"))


def test_only_the_hosts_of_a_library_are_asked(shelf, tmp_path):
    """Also when one of them sends the download somewhere else, or names a file that is not its own."""
    shelf.sent_to = "somewhere.example"
    with pytest.raises(ValueError, match="somewhere.example does not belong to ambientCG"):
        library.bring(part('surface "ambientcg:Moss001" size 1'), tmp_path / "x", shelf.settings)
    include = shelf.answers["/files/stones"]["gltf"]["1k"]["gltf"]["include"]
    include["../../../outside.bin"] = include["stones.bin"]
    with pytest.raises(ValueError, match="names a file that is not its own"):
        library.bring(part('object "polyhaven:stones" piece 1'), tmp_path / "x", shelf.settings)
    assert not [name for name in shelf.asked if "somewhere" in name] and not list(tmp_path.rglob("outside*"))


def test_find_lists_the_best_fit_first(shelf):
    found = library.find("surface", "wet mud", shelf.settings)
    assert [item["scan"] for item in found] == ["ambientcg:Moss001", "polyhaven:mud", "polyhaven:dry_mud"]
    assert found[1]["page"] == "https://polyhaven.com/a/mud" and "liked" in found[1]
