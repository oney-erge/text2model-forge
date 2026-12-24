from __future__ import annotations

from pathlib import Path

from PIL import Image


ADAPTER = Path(__file__).resolve().parents[1] / "resources" / "adapters" / "instantmesh_worker.py"


def _load_adapter_namespace() -> dict:
    namespace = {"__name__": "instantmesh_contract_test"}
    exec(compile(ADAPTER.read_text(encoding="utf-8"), str(ADAPTER), "exec"), namespace)
    return namespace


def test_instantmesh_requires_meaningful_rgba_mask(tmp_path) -> None:
    valid = tmp_path / "valid.png"
    image = Image.new("RGBA", (20, 20), (255, 255, 255, 0))
    for x in range(5, 15):
        for y in range(5, 15):
            image.putpixel((x, y), (50, 150, 50, 255))
    image.save(valid)

    rgb = tmp_path / "rgb.png"
    Image.new("RGB", (20, 20), (255, 255, 255)).save(rgb)
    opaque = tmp_path / "opaque.png"
    Image.new("RGBA", (20, 20), (255, 255, 255, 255)).save(opaque)

    valid_alpha = _load_adapter_namespace()["_valid_alpha"]
    assert valid_alpha(valid) is True
    assert valid_alpha(rgb) is False
    assert valid_alpha(opaque) is False


def test_instantmesh_composites_owned_rgba_over_white(tmp_path) -> None:
    source = tmp_path / "source.png"
    image = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    for x in range(2, 8):
        for y in range(2, 8):
            image.putpixel((x, y), (10, 20, 30, 255))
    image.save(source)

    composite_on_white = _load_adapter_namespace()["_composite_on_white"]
    result = composite_on_white(source)

    assert result.mode == "RGB"
    assert result.size == (10, 10)
    assert result.getpixel((0, 0)) == (255, 255, 255)
    assert result.getpixel((5, 5)) == (10, 20, 30)


def test_instantmesh_bodies_leave_upright_facing_front_with_their_sides_kept() -> None:
    import numpy as np
    import trimesh

    # A body as run.py writes it: 2 m tall along -z, toes pointing to +x, a pouch on its left at +y.
    body = trimesh.creation.box(extents=(0.3, 0.6, 2.0))
    toes = trimesh.creation.box(extents=(0.3, 0.2, 0.1)).apply_translation((0.25, 0.0, 0.95))
    pouch = trimesh.creation.box(extents=(0.1, 0.1, 0.1)).apply_translation((0.0, 0.35, -0.2))
    mesh = trimesh.util.concatenate([body, toes, pouch])
    outward = lambda m: float((m.face_normals * (m.triangles_center - m.centroid)).sum(1).mean())  # noqa: E731
    assert outward(mesh) > 0

    out = _load_adapter_namespace()["_to_gltf_frame"](mesh)
    v = np.asarray(out.vertices)
    assert np.ptp(v, axis=0).argmax() == 1                       # tall along y, glTF's up
    feet = v[v[:, 1] < v[:, 1].min() + 0.05]
    assert feet[:, 2].max() > 0.3                                 # the toes point to +z, glTF's front (Blender's -Y)
    assert v[:, 0].max() > 0.35 and v[:, 0].min() > -0.31          # the pouch is on +x, the left
    assert outward(out) > 0                                       # the mirror turned the winding with it
