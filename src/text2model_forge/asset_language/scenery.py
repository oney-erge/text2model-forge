"""Generated ground, buildings and trees for the diorama kit.

Surfaces drawn from above become one ground picture with the road blended into the grass. Sculpted set
pieces are painted once and copied wherever the program places or scatters them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .embody import depth, painted_prop, sized
from .projected_paint import Coat, paint_mesh

ROAD = "road"


def _noise(shape, cell, rng):
    """Smooth values from 0 to 1 whose features are about `cell` pixels wide."""
    from scipy.ndimage import zoom

    coarse = rng.random([max(2, int(np.ceil(n / cell)) + 3) for n in shape])
    smooth = zoom(coarse, cell, order=3)[: shape[0] + cell, : shape[1] + cell]
    dy, dx = rng.integers(0, cell, 2)
    out = smooth[dy:dy + shape[0], dx:dx + shape[1]]
    return np.clip((out - out.min()) / max(1e-9, np.ptp(out)), 0, 1)


def _tiled(image, shape, shift):
    """Cover an area by mirroring the picture at each edge, so no edge shows."""
    h, w = image.shape[:2]
    y = (np.arange(shape[0]) + shift[0]) % (2 * h)
    x = (np.arange(shape[1]) + shift[1]) % (2 * w)
    return image[np.where(y < h, y, 2 * h - 1 - y)][:, np.where(x < w, x, 2 * w - 1 - x)]


def _spread(path: Path, metres, scale, shape, rng):
    """One drawn surface over the whole ground. Two shifted copies mixed by noise hide the mirrored repeats."""
    with Image.open(path) as image:
        side = max(8, round(metres * scale))
        tile = np.asarray(image.convert("RGB").resize((side, side), Image.LANCZOS), np.float32)
    # Drawings are a little brighter in the middle, which would show as a grid.
    from scipy.ndimage import gaussian_filter

    broad = np.stack([gaussian_filter(tile[..., i], side / 5, mode="mirror") for i in range(3)], axis=-1)
    tile = np.clip(tile - broad + broad.mean(axis=(0, 1)), 0, 255)
    first = _tiled(tile, shape, rng.integers(0, 2 * side, 2))
    second = _tiled(np.rot90(tile), shape, rng.integers(0, 2 * side, 2))
    mix = np.clip((_noise(shape, max(4, side // 2), rng) - 0.5) * 6 + 0.5, 0, 1)[..., None]
    return first * (1 - mix) + second * mix


def ground_picture(art: Path, parts, half, road_half, rng, limit=8192):
    """Paint the ground from above: grass, the road through it and soft light and dark patches. Rows run from the far end."""
    ground, road = parts["ground"].picture, parts.get(ROAD) and parts[ROAD].picture
    with Image.open(art / "ground" / "front.png") as image:
        scale = image.width / ground.size
    if road:
        with Image.open(art / ROAD / "front.png") as image:
            scale = max(scale, image.width / road.size)
    scale = min(scale, limit / (2 * half[1]))
    shape = (round(2 * half[1] * scale), round(2 * half[0] * scale))
    picture = _spread(art / "ground" / "front.png", ground.size, scale, shape, rng)
    if road:
        z = np.linspace(-half[1], half[1], shape[0])[:, None]
        x = np.abs(np.linspace(-half[0], half[0], shape[1]))[None]
        edge = np.vectorize(road_half)(z) - x
        # Grass creeps over the edge in clumps, and the ground beside the road is worn and dark.
        ragged = edge + 0.55 * (_noise(shape, max(4, round(0.45 * scale)), rng) - 0.5) + 0.18 * (_noise(shape, max(4, round(0.09 * scale)), rng) - 0.5)
        cover = np.clip(ragged / 0.14 + 0.5, 0, 1)[..., None]
        worn = np.clip(1 - np.abs(ragged + 0.05) / 0.3, 0, 1)[..., None]
        picture = picture * (1 - cover) + _spread(art / ROAD / "front.png", road.size, scale, shape, rng) * cover
        picture *= 1 - 0.22 * worn
    broad = _noise(shape, max(4, round(3.0 * scale)), rng)[..., None]
    picture *= 0.88 + 0.24 * broad
    return Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8))


def textured_ground(scene, node, image: Image.Image, half):
    """A flat plane with the picture on it."""
    x, z = half
    points = np.array([(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z)], float)
    paint_mesh(scene, node, points, Coat(np.arange(4), np.array([(0, 2, 1), (0, 3, 2)]), np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float), image, {}))


def copies(program, piece, half, road_half, rng):
    """Where every copy of a set piece stands: x, z, heading in radians, scale."""
    spots = [(p.x, p.z, np.radians(p.turn), p.scale) for p in program.places if p.part == piece.id]
    for s in program.scatters:
        if s.part != piece.id:
            continue
        # Even steps along the road with a little disorder look planted by nature. Pure chance leaves clumps and holes.
        sides = rng.permutation(np.resize([-1, 1], s.count))
        for side in (-1, 1):
            n = int((sides == side).sum())
            for i in range(n):
                z = -half[1] + 2 * half[1] * (i + rng.uniform(0.15, 0.85)) / n
                x = side * (road_half(z) + rng.uniform(s.near, s.far))
                spots.append((x, z, rng.uniform(-0.6, 0.6), s.scale * rng.uniform(0.82, 1.18)))
    return spots or [(0.0, 0.0, 0.0, 1.0)]


def set_piece(scene, program, piece, parent, art: Path, half, road_half, rng):
    spec = sized(piece, art / piece.id).sculpt
    vertices, coat = painted_prop(art / piece.id, spec.size, 0.0, spec.roll, program.tone, depth(spec))
    spots = copies(program, piece, half, road_half, rng)
    mesh = None
    for i, (x, z, turn, scale) in enumerate(spots):
        name = piece.id if i == 0 else f"{piece.id}_{i + 1}"
        scene.node(name, piece.id, parent, (x, 0, z))
        node = scene.doc["nodes"][scene.ids[name]]
        node["rotation"] = [0, float(np.sin(turn / 2)), 0, float(np.cos(turn / 2))]
        node["scale"] = [float(scale)] * 3
        if mesh is None:
            mesh = paint_mesh(scene, name, vertices, coat, glow=program.glow)
        else:
            node["mesh"] = mesh
            scene.bindings[piece.id].append({"node": name, "mesh": mesh, "primitive": 0, "finish": "painted"})
    # Where each copy stands and how high it reaches, for a game that lights the lamps or lets somebody climb the wall.
    high = float(np.asarray(vertices)[:, 1].max())
    stands = [[round(float(x), 3), round(float(z), 3), round(high * float(scale), 3)] for x, z, _, scale in spots]
    return {"part": piece.id, "copies": len(spots), "triangles": len(coat.faces), "stands": stands, **coat.report}
