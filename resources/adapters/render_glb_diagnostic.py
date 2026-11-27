"""Dependency-light orthographic GLB diagnostic renderer for research candidates."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from text2model_forge.mesh_metrics import face_component_sizes


def _rotation_y(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    return np.array(
        [[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]],
        dtype=np.float64,
    )


# Generator output reaches millions of triangles, mostly smaller than a pixel: drawing them one by one took 11 s
# per candidate. Above this count each triangle is splatted as seven points with numpy instead.
SPLAT_ABOVE = 150_000


def _splat(rotated: np.ndarray, screen: np.ndarray, faces: np.ndarray, size: int) -> Image.Image:
    triangles = rotated[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    alignment = np.divide(np.abs(normals[:, 2]), lengths, out=np.zeros_like(lengths), where=valid)
    light = np.clip(0.25 + 0.75 * alignment, 0, 1)[valid]
    corners = screen[faces[valid]]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    points = np.concatenate([a, b, c, (a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3])
    shades = np.tile(light, 7)
    x = np.clip(points[:, 0].astype(np.int64), 0, size - 1)
    y = np.clip(points[:, 1].astype(np.int64), 0, size - 1)
    nearest_first = np.argsort(-points[:, 2], kind="stable")
    cells, first = np.unique((y * size + x)[nearest_first], return_index=True)
    picked = shades[nearest_first][first]
    canvas = np.zeros((size * size, 3), np.uint8)
    canvas[:] = (24, 27, 32)
    canvas[cells] = np.column_stack([55 + 80 * picked, 75 + 105 * picked, 55 + 65 * picked]).astype(np.uint8)
    canvas = canvas.reshape(size, size, 3)
    filled = np.zeros(size * size, bool)
    filled[cells] = True
    filled = filled.reshape(size, size)
    # Close single-pixel gaps between splats from the pixel to the left or above.
    for axis in (0, 1):
        gap = ~filled & np.roll(filled, 1, axis=axis) & np.roll(filled, -1, axis=axis)
        canvas[gap] = np.roll(canvas, 1, axis=axis)[gap]
        filled |= gap
    return Image.fromarray(canvas)


def render_view(vertices: np.ndarray, faces: np.ndarray, rotation_degrees: float, size: int = 512) -> Image.Image:
    rotated = vertices @ _rotation_y(rotation_degrees).T
    center = (rotated.min(axis=0) + rotated.max(axis=0)) / 2
    rotated = rotated - center
    span = max(float(np.ptp(rotated[:, 0])), float(np.ptp(rotated[:, 1])), 1e-9)
    scale = size * 0.84 / span
    screen = np.column_stack(
        [size / 2 + rotated[:, 0] * scale, size / 2 - rotated[:, 1] * scale, rotated[:, 2]]
    )
    if len(faces) > SPLAT_ABOVE:
        return _splat(rotated, screen, faces, size)
    image = Image.new("RGB", (size, size), (24, 27, 32))
    draw = ImageDraw.Draw(image)
    face_depth = screen[faces, 2].mean(axis=1)
    triangles = rotated[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    alignment = np.divide(np.abs(normals[:, 2]), lengths, out=np.zeros_like(lengths), where=valid)
    lights = np.clip(0.25 + 0.75 * alignment, 0, 1)
    for face_index in np.argsort(face_depth):
        if not valid[face_index]:
            continue
        indices = faces[face_index]
        light = float(lights[face_index])
        color = (
            int(55 + 80 * light),
            int(75 + 105 * light),
            int(55 + 65 * light),
        )
        points = [(float(screen[index, 0]), float(screen[index, 1])) for index in indices]
        draw.polygon(points, fill=color)
    return image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loaded = trimesh.load(args.input, force="scene")
    meshes = [geometry for geometry in loaded.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
    if not meshes:
        raise RuntimeError("GLB contains no triangle mesh")
    mesh = trimesh.util.concatenate(meshes)
    views = [render_view(mesh.vertices, mesh.faces, angle) for angle in (0, 45, 90, 180)]
    sheet = Image.new("RGB", (1024, 1024), (15, 17, 20))
    for image, position in zip(views, ((0, 0), (512, 0), (0, 512), (512, 512))):
        sheet.paste(image, position)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(
        {
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "components": len(face_component_sizes(mesh)),
            "watertight": bool(mesh.is_watertight),
            "bounds": mesh.bounds.tolist(),
            "output": str(args.output),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
