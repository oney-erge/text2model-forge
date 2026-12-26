"""Generated ground, buildings and trees for the diorama kit.

Surfaces drawn from above become one ground picture with the road blended into the grass. Sculpted set
pieces are painted once and copied wherever the program places or scatters them. What comes from a library
stands beside them with the paint and the relief it was scanned with.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from .embody import depth, painted_prop, sized
from .gltf_parts import Carrier
from .library import brought, thing
from .projected_paint import Coat, paint_mesh, textures

ROAD = "road"
AT_ONCE = 6  # set pieces painted side by side. Each takes a few hundred megabytes while it is worked on


def _noise(shape, cell, rng):
    """Smooth values from 0 to 1 whose features are about `cell` pixels wide."""
    from scipy.ndimage import zoom

    coarse = rng.random([max(2, int(np.ceil(n / cell)) + 3) for n in shape])
    # Every row is made of the same few curves, and so is every column.
    down, across = (zoom(np.eye(n), (cell, 1), order=3)[start:start + size]
                    for n, start, size in zip(coarse.shape, rng.integers(0, cell, 2), shape))
    out = down @ coarse @ across.T
    return np.clip((out - out.min()) / max(1e-9, np.ptp(out)), 0, 1)


def _seam(cost):
    """The cheapest way from the top to the bottom of a table of costs, at most one step aside in each row."""
    total = np.full((len(cost), cost.shape[1] + 2), np.inf, np.float32)
    total[:, 1:-1] = cost
    for above, row in zip(total, total[1:]):
        row[1:-1] += np.minimum(np.minimum(above[:-2], above[1:-1]), above[2:])
    total = total[:, 1:-1]
    path = np.empty(len(cost), int)
    path[-1] = total[-1].argmin()
    for y in range(len(cost) - 2, -1, -1):
        low = max(0, path[y + 1] - 1)
        path[y] = low + total[y, low:path[y + 1] + 2].argmin()
    return path


def _quilted(tile, shape, rng):
    """Cover an area with patches from random places of a drawing, each joined to its neighbours where the difference shows least.

    Nothing is turned or mirrored, so the light keeps its side and no pebble meets its own reflection. (Efros and Freeman 2001)"""
    side = min(tile.shape[:2])
    patch = max(4, side // 3)
    lap = max(2, patch // 4)
    step = patch - lap
    out = np.zeros((shape[0] + patch, shape[1] + patch, 3), np.float32)
    across = np.arange(lap)[None]

    def difference(new, old):
        return ((new - old) ** 2).sum(axis=2)

    for top in range(0, shape[0], step):
        for left in range(0, shape[1], step):
            here = out[top:top + patch, left:left + patch]
            best, least = None, np.inf
            for y, x in rng.integers(0, (tile.shape[0] - patch + 1, tile.shape[1] - patch + 1), (12, 2)):
                piece = tile[y:y + patch, x:x + patch]
                miss = (difference(piece[::4, :lap:4], here[::4, :lap:4]).sum() if left else 0) + (difference(piece[:lap:4, ::4], here[:lap:4, ::4]).sum() if top else 0)
                if miss < least:
                    best, least = piece, miss
            take = np.ones((patch, patch), np.float32)
            # The seam is three pixels soft.
            if left:
                cut = _seam(difference(best[:, :lap], here[:, :lap]))[:, None]
                take[:, :lap] = np.clip((across - cut) / 3 + 0.5, 0, 1)
            if top:
                cut = _seam(difference(best[:lap], here[:lap]).T)[:, None]
                take[:lap] = np.minimum(take[:lap], np.clip((across - cut) / 3 + 0.5, 0, 1).T)
            out[top:top + patch, left:left + patch] = here + (best - here) * take[..., None]
    return out[:shape[0], :shape[1]]


def _tile(path: Path, metres, scale):
    """A drawn surface in the size it has on the ground, evenly lit."""
    with Image.open(path) as image:
        side = max(8, round(metres * scale))
        tile = np.asarray(image.convert("RGB").resize((side, side), Image.LANCZOS), np.float32)
    # Drawings are a little brighter in the middle, which would show as patches.
    from scipy.ndimage import gaussian_filter

    small = Image.fromarray(tile.astype(np.uint8)).resize((40, 40), Image.BOX)
    broad = gaussian_filter(np.asarray(small, np.float32), (8, 8, 0), mode="mirror")
    broad = np.stack([np.asarray(Image.fromarray(broad[..., i]).resize((side, side), Image.BICUBIC)) for i in range(3)], axis=-1)
    return np.clip(tile - broad + broad.mean(axis=(0, 1)), 0, 255)


def _spread(path: Path, metres, scale, shape, rng):
    """One drawn surface over the whole ground."""
    return _quilted(_tile(path, metres, scale), shape, rng)


def _fitted(tile, across, along, scale):
    """A built surface, such as a floor of planks or a carpet, along its own sides: whole, with its middle in the middle of the
    piece. Where the piece goes on beyond the drawing, the drawing goes back the way it came, so every joint meets itself."""
    from scipy.ndimage import map_coordinates

    at = [way * scale + (size - 1) / 2 for way, size in zip((along, across), tile.shape[:2], strict=True)]
    return np.stack([map_coordinates(tile[..., i], at, order=1, mode="mirror") for i in range(3)], axis=-1)


class Road:
    """Where the road of a set is, on ground of a size. Without a path it is the kit's own: along the length, a little wider and narrower on its way."""

    def __init__(self, half, straight, path=None):
        self.half, self.straight, self.path = half, straight, path
        if path:
            self.points = np.array([(spot.x, spot.z) for spot in path.points], float)
            self.along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))])

    def _away(self, x, z):
        """Metres from the middle of a road with a path."""
        x, z = np.asarray(x, np.float32), np.asarray(z, np.float32)
        away = np.full(np.broadcast(x, z).shape, np.inf, np.float32)
        for (ax, az), (bx, bz) in pairwise(self.points.astype(np.float32)):
            way = np.clip(((x - ax) * (bx - ax) + (z - az) * (bz - az)) / ((bx - ax) ** 2 + (bz - az) ** 2), 0, 1)
            away = np.minimum(away, np.hypot(x - ax - way * (bx - ax), z - az - way * (bz - az)))
        return away

    def inside(self, shape):
        """How far inside the road every point of the ground picture is, in metres. Rows run from the far end."""
        z = np.linspace(-self.half[1], self.half[1], shape[0])[:, None]
        if not self.path:
            return np.vectorize(self.straight)(z) - np.abs(np.linspace(-self.half[0], self.half[0], shape[1]))[None]
        return self.path.width / 2 - self._away(np.linspace(-self.half[0], self.half[0], shape[1])[None], z)

    def free(self, x, z, near):
        """Whether a spot is on the ground and as far from the road as asked. The inside of a bend is nearer to the next stretch than to its own."""
        return not self.path or (abs(x) <= self.half[0] and abs(z) <= self.half[1] and float(self._away(x, z)) - self.path.width / 2 >= near - 1e-4)

    def beside(self, at, steps, side, beyond):
        """The point `beyond` metres outside the edge of the road on one side, `at` of `steps` along it."""
        if not self.path:
            z = -self.half[1] + 2 * self.half[1] * at / steps
            return side * (self.straight(z) + beyond), z
        far = self.along[-1] * at / steps
        leg = min(int(np.searchsorted(self.along, far, side="right")) - 1, len(self.points) - 2)
        way = (self.points[leg + 1] - self.points[leg]) / (self.along[leg + 1] - self.along[leg])
        # Side 1 is on the right of somebody who walks from the far end.
        x, z = self.points[leg] + way * (far - self.along[leg]) + side * (self.path.width / 2 + beyond) * np.array([way[1], -way[0]])
        return float(x), float(z)


def surface(piece, art: Path) -> tuple[Path, float]:
    """The picture of a drawn or scanned surface, and how many metres it covers."""
    if piece.scan:
        about = brought(art / piece.id)
        return art / piece.id / about["files"]["color"], about["metres"]
    return art / piece.id / "front.png", piece.picture.size


def _lay(picture, layer, drawn, scale, half, rng):
    """Paint one more surface into the picture of the ground, where a lay line puts it."""
    turn = np.radians(layer.turn)
    c, s = np.cos(turn), np.sin(turn)
    least = min(layer.width, layer.length) / 2
    # The part of the picture that it can reach. Bays, tongues and the frayed edge of a shore go this many times beyond its
    # size; a smaller window would cut them off along a straight line.
    beyond = 1.02 if layer.edge == "straight" else 1.35 + 0.45 / least
    across, along = (beyond * (abs(a) * layer.width / 2 + abs(b) * layer.length / 2) + 0.1 for a, b in ((c, s), (s, c)))
    (left, right), (top, bottom) = (
        np.clip([round((at - reach + side) * scale), round((at + reach + side) * scale)], 0, size)
        for at, reach, side, size in ((layer.x, across, half[0], picture.shape[1]), (layer.z, along, half[1], picture.shape[0])))
    if left >= right or top >= bottom:
        return
    x = np.arange(left, right, dtype=np.float32)[None] / scale - half[0] - layer.x
    z = np.arange(top, bottom, dtype=np.float32)[:, None] / scale - half[1] - layer.z
    # Metres from its middle along its own sides. A turn goes the same way as that of a set piece.
    across, along = x * c - z * s, x * s + z * c
    u, v = np.abs(across), np.abs(along)
    shape = (bottom - top, right - left)
    if layer.edge == "straight":
        new = _fitted(_tile(*drawn, scale), across, along, scale)
        inside = np.minimum(layer.width / 2 - u, layer.length / 2 - v)
        cover, rim = np.clip(inside * scale + 0.5, 0, 1), 0.45 * np.clip(1 - np.abs(inside) / 0.07, 0, 1)
    else:
        new = _spread(*drawn, scale, shape, rng)
        inside = (1 - np.hypot(u / (layer.width / 2), v / (layer.length / 2))) * least
        # A shore has bays and tongues, and the same frayed edge as the road.
        inside = inside + 0.7 * least * (_noise(shape, max(4, round(0.9 * scale)), rng) - 0.5) + 0.2 * (_noise(shape, max(4, round(0.09 * scale)), rng) - 0.5)
        cover, rim = np.clip(inside / 0.12 + 0.5, 0, 1), 0.28 * np.clip(1 - np.abs(inside + 0.05) / 0.3, 0, 1)
    here = picture[top:bottom, left:right]
    here += (new - here) * cover[..., None]
    here *= 1 - rim[..., None]


def ground_picture(art: Path, parts, course, rng, layers=(), limit=8192):
    """Paint the ground from above: grass, the road through it, what is laid over both, and soft light and dark. Rows run from the far end."""
    half = course.half
    ground, road = surface(parts["ground"], art), ROAD in parts and surface(parts[ROAD], art)
    with Image.open(ground[0]) as image:
        scale = image.width / ground[1]
    if road:
        with Image.open(road[0]) as image:
            scale = max(scale, image.width / road[1])
    scale = min(scale, limit / (2 * half[1]))
    shape = (round(2 * half[1] * scale), round(2 * half[0] * scale))
    picture = _spread(*ground, scale, shape, rng)
    if road:
        edge = course.inside(shape)
        # Grass creeps over the edge in clumps, and the ground beside the road is worn and dark. Laid stone ends in a line, with a dark joint along it.
        clumps, soft, dark = (0.05, 0.05, 0.12) if course.path and course.path.edge else (0.55, 0.14, 0.3)
        ragged = edge + clumps * (_noise(shape, max(4, round(0.45 * scale)), rng) - 0.5) + 0.33 * clumps * (_noise(shape, max(4, round(0.09 * scale)), rng) - 0.5)
        cover = np.clip(ragged / soft + 0.5, 0, 1)[..., None]
        worn = np.clip(1 - np.abs(ragged + 0.05) / dark, 0, 1)[..., None]
        picture = picture * (1 - cover) + _spread(*road, scale, shape, rng) * cover
        picture *= 1 - 0.22 * worn
    for layer in layers:
        _lay(picture, layer, surface(parts[layer.part], art), scale, half, rng)
    broad = _noise(shape, max(4, round(3.0 * scale)), rng)[..., None]
    picture *= 0.88 + 0.24 * broad
    return Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8))


def textured_ground(scene, node, coated, half):
    """A flat plane with the picture on it."""
    x, z = half
    _, coat, files = coated
    paint_mesh(scene, node, np.array([(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z)], float), coat, files=files)


def extents(program, art: Path) -> dict[str, tuple[float, float]]:
    """Half the width and the height in metres of every set piece."""
    from .embody import _load

    found = {}
    for piece in program.parts:
        if piece.sculpt:
            size = np.ptp(_load(art / piece.id / "mesh.glb")[0], axis=0)
            high = sized(piece, art / piece.id).sculpt.size
            found[piece.id] = float(max(size[0], size[2]) / size[1] * high / 2), high
        elif piece.solid:
            wide, high, deep = brought(art / piece.id)["box"]
            found[piece.id] = max(wide, deep) / 2, high
    return found


def _hides(spot, size, other, its, elevation) -> bool:
    """Whether something here grows into another piece or, seen from the camera, stands in front of a good part of it."""
    (x, z, wide, high), (ox, oz, owide, ohigh) = (*spot, *size), (*other, *its)
    if np.hypot(x - ox, z - oz) < 0.6 * (wide + owide):
        return True
    if elevation is None or z < oz:
        return False
    rise, lean = np.cos(np.radians(elevation)), np.sin(np.radians(elevation))
    across = min(x + wide, ox + owide) - max(x - wide, ox - owide)
    # Up the picture: the ground runs up with the distance, and what stands on it rises from there.
    along = min(high * rise - z * lean, ohigh * rise - oz * lean) - max(-z * lean, -oz * lean)
    return across > 0 and along > 0 and across * along > 0.25 * (2 * owide * ohigh * rise)


def copies(program, piece, road, rng, sizes=None):
    """Where every copy of a set piece stands: x, z, heading in radians, scale.

    What is scattered gives way to what the program placed, so a tree never stands in front of a statue that somebody put there.
    A piece on its own stands in the middle. Among placed pieces, one that has no place stands nowhere: a shared file often
    brings more pieces than one scene uses, and they must not end up on its road."""
    spots = [(p.x, p.z, np.radians(p.turn), p.scale) for p in program.places if p.part == piece.id]
    placed = [((p.x, p.z), tuple(p.scale * v for v in sizes[p.part])) for p in program.places if p.part in (sizes or {})]
    elevation = program.camera.elevation if program.camera else None
    for s in program.scatters:
        if s.part != piece.id:
            continue
        # Even steps along the road with a little disorder look planted by nature. Pure chance leaves clumps and holes.
        sides = rng.permutation(np.resize([-1, 1], s.count))
        for side in (-1, 1):
            n = int((sides == side).sum())
            for i in range(n):
                for chance in range(60):
                    # First near its own step, then anywhere along the road.
                    at = i + rng.uniform(0.15, 0.85) if chance < 20 else rng.uniform(0, n)
                    x, z = road.beside(at, n, side, rng.uniform(s.near, s.far))
                    own = tuple(s.scale * v for v in (sizes or {}).get(piece.id, (0, 0)))
                    if road.free(x, z, s.near) and not any(_hides((x, z), own, *other, elevation) for other in placed):
                        spots.append((x, z, rng.uniform(-0.6, 0.6), s.scale * rng.uniform(0.82, 1.18)))
                        break
    return spots or ([] if program.places or program.scatters else [(0.0, 0.0, 0.0, 1.0)])


def painted(program, art: Path, ground) -> dict[str, tuple]:
    """Every set piece and the ground with their paint and the files of it. None depends on another, so several are painted
    at once. `ground` paints the picture of the ground."""
    def one(piece):
        if not piece.sculpt:
            coat = Coat(np.arange(4), np.array([(0, 2, 1), (0, 3, 2)]), np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float), ground(), {})
            return None, coat, textures(coat)
        spec = sized(piece, art / piece.id).sculpt
        vertices, coat = painted_prop(art / piece.id, spec.size, 0.0, spec.roll, program.tone, depth(spec))
        return vertices, coat, textures(coat, program.glow)

    # The ground takes longest, so it goes first.
    pieces = sorted((p for p in program.parts if p.sculpt or p.id == "ground" and p.covers is not None), key=lambda p: p.id != "ground")
    with ThreadPoolExecutor(AT_ONCE) as pool:
        return dict(zip([p.id for p in pieces], pool.map(one, pieces)))


def _scan_mesh(scene, folder: Path) -> int:
    """Take a scanned thing into the scene with its own paint, relief and gloss."""
    mesh = Carrier(*thing(folder), scene.doc, scene.binary).take("meshes", 0)
    scene.binary.extend(b"\0" * (-len(scene.binary) % 4))
    return mesh


def set_piece(scene, program, piece, parent, coated, road, rng, sizes, art=None):
    """Put every copy of a piece into the scene. `coated` is a painted one. Without it the piece is a scan, which `art` has as it is."""
    vertices, coat, files = coated or (None, None, None)
    spots, finish, mesh = copies(program, piece, road, rng, sizes), "painted" if coated else "scanned", None
    for i, (x, z, turn, scale) in enumerate(spots):
        name = piece.id if i == 0 else f"{piece.id}_{i + 1}"
        scene.node(name, piece.id, parent, (x, 0, z))
        node = scene.doc["nodes"][scene.ids[name]]
        node["rotation"] = [0, float(np.sin(turn / 2)), 0, float(np.cos(turn / 2))]
        node["scale"] = [float(scale)] * 3
        if mesh is None and coated:
            mesh = paint_mesh(scene, name, vertices, coat, glow=program.glow, files=files)
            continue
        mesh = _scan_mesh(scene, art / piece.id) if mesh is None else mesh
        node["mesh"] = mesh
        scene.bindings[piece.id].append({"node": name, "mesh": mesh, "primitive": 0, "finish": finish})
    about = {"triangles": len(coat.faces), **coat.report} if coated else {"source": piece.scan.source}
    # Where each copy stands and how high it reaches, for a game that lights the lamps or lets somebody climb the wall.
    high = float(np.asarray(vertices)[:, 1].max()) if coated else sizes[piece.id][1]
    stands = [[round(float(x), 3), round(float(z), 3), round(high * float(scale), 3)] for x, z, _, scale in spots]
    return {"part": piece.id, "shape": piece.shape, "paint": piece.paint, "copies": len(spots), "stands": stands, **about}
