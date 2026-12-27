"""Paint a reconstructed mesh with drawings of it.

Each drawing has a turn: how far the camera went around the model, in degrees, from the front at 0 to the back at
180. It may also have a tilt: how far the camera then rose to look down. Surfaces a drawing shows use that drawing as
their texture. The rest takes the colour of the painted surface around it and stores it in small cells of the same
texture. The result is one ordinary textured mesh, which needs no special shader. `look` gives the picture from any
turn and tilt, so a drawing model can paint what no drawing shows yet, and `viewpoint` finds the turn and tilt that a
finished drawing was made from.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

ROUND = 0.75  # this much of the outline from the front has to be there from the side
CELL = 4  # pixels along one side of a cell, which holds one triangle
TURNS, TILTS, STEP = range(-60, 61, 15), (0, 15, 30, 45), 15  # degrees; where the camera of a drawing may have stood
FITS = 0.5  # the share of both outlines that agrees, at least, where a drawing and a model show the same thing
BESIDE = range(-105, 106, 15)  # and where it may have stood for something that is drawn from its side


@dataclass(frozen=True)
class Coat:
    """A texture and the mesh corners that read it. `source` names the original vertex of every new one."""

    source: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    image: Image.Image
    report: dict
    gloss: Image.Image | None = None  # roughness in green and metal in blue, where the paint came with them
    drawn: int | None = None  # columns of the picture that are drawings. Beyond them are the colours of what no drawing shows


@dataclass(frozen=True)
class Own:
    """The surface that a generator made itself: where every corner of a triangle lies on its picture, and what is there."""

    uv: np.ndarray
    image: Image.Image
    gloss: Image.Image | None

    def coat(self, faces) -> Coat:
        """The same surface as paint. A point is split where the picture is cut."""
        corner = np.column_stack([faces.reshape(-1, 1), np.round(self.uv.reshape(-1, 2) * 2**20).astype(np.int64)])
        _, first, back = np.unique(corner, axis=0, return_index=True, return_inverse=True)
        return Coat(faces.ravel()[first], back.reshape(-1, 3), self.uv.reshape(-1, 2)[first], self.image, {"own_surface": True, "texture": list(self.image.size)}, self.gloss)


def _sample(image, x, y):
    h, w = image.shape[:2]
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    a, b = (x - i)[:, None], (y - j)[:, None]
    return (image[j, i] * (1 - a) + image[j, i + 1] * a) * (1 - b) + (image[j + 1, i] * (1 - a) + image[j + 1, i + 1] * a) * b


def normals(vertices, faces):
    corner = vertices[faces]
    flat = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    total = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(total, faces[:, i], flat)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class _View:
    colour: np.ndarray
    trust: np.ndarray
    overlap: float
    at: np.ndarray  # pixel of every vertex
    picture: np.ndarray  # paint grown past its outline, so filtering never reads the backdrop
    shown: np.ndarray | None = None  # trust in every triangle, where a view knows more than its corners do


def turned(vectors, turn, tilt=0.0):
    """Directions or places as a camera sees them that went `turn` degrees around and rose by `tilt`: right, up, towards it."""
    across, along = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y, z = vectors.T
    right, near = across * x - along * z, along * x + across * z
    if not tilt:
        return np.column_stack([right, y, near])
    level, down = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    return np.column_stack([right, level * y - down * near, down * y + level * near])


def look(vertices, faces, coat: Coat, turn: float, height: int, tilt: float = 0.0) -> Image.Image:
    """The painted model from one side with a little shade for its shape, trimmed to its outline."""
    from .appearance_audit import _first_hit

    seen = turned(vertices, turn, tilt)
    low, high = seen.min(axis=0), seen.max(axis=0)
    scale = (height - 1) / (high[1] - low[1])
    shape = height, int(np.ceil((high[0] - low[0]) * scale)) + 1
    _, ids, inner = _first_hit(np.column_stack([seen[:, 0] - low[0], high[1] - seen[:, 1]]) * scale, seen[:, 2], faces, shape)
    hit = ids >= 0
    face, inner = ids[hit], inner[hit].astype(float)
    texture = np.asarray(coat.image, float)
    at = np.einsum("ij,ijk->ik", inner, coat.uv[coat.faces[face]]) * (texture.shape[1], texture.shape[0]) - 0.5
    normal = np.einsum("ij,ijk->ik", inner, turned(normals(vertices, faces), turn, tilt)[faces[face]])
    lamp = np.array([-0.35, 0.55, 0.75]) / np.linalg.norm([0.35, 0.55, 0.75])
    out = np.zeros((*shape, 4), np.uint8)
    out[hit, :3] = np.clip(_sample(texture, at[:, 0], at[:, 1]) * (0.55 + 0.68 * np.clip(normal @ lamp, 0, 1))[:, None], 0, 255)
    out[hit, 3] = 255
    return Image.fromarray(out)


def plain(coat: Coat) -> Coat:
    """The same surface in the one colour that is most of it."""
    texture = np.asarray(coat.image.convert("RGB"), float)
    colour = np.median(_sample(texture, *(coat.uv * (texture.shape[1], texture.shape[0]) - 0.5).T), axis=0)
    return replace(coat, image=Image.new("RGB", coat.image.size, tuple(int(c) for c in colour)))


def _steps(field):
    """How much a picture changes from one pixel to the next, a little blurred, so lines that nearly meet still count."""
    from scipy.ndimage import gaussian_filter

    down, across = np.diff(field, axis=0, append=field[-1:]), np.diff(field, axis=1, append=field[:, -1:])
    return gaussian_filter(np.minimum(np.sqrt((down**2 + across**2).sum(axis=2)), 1), 1.2)


def viewpoint(vertices, faces, image: Image.Image, wide: bool = False) -> tuple[tuple[int, int], float]:
    """The turn and tilt a drawing was made from, and the share of both outlines that agrees there. `wide` also looks beside the model.

    A reconstructed model stands straight and faces the front, whatever corner of it the drawing shows. The outline finds that
    corner. A round or a square thing has nearly the same outline from many sides, so the edges inside it count too: a drawing
    changes its colour where the surface changes its direction. A tie goes to the straight view."""
    from .appearance_audit import _first_hit

    tall = 128
    wide = max(24, round(image.width * tall / image.height))
    small = np.asarray(image.convert("RGBA").resize((wide, tall), Image.BOX), float)
    drawn, cover = small[..., 3] >= 128, small[..., 3:] / 255
    if not drawn.any():
        raise ValueError("the drawing is empty")
    ink, facing = _steps((small[..., :3] * cover + 90 * (1 - cover)) / 255), normals(vertices, faces)
    fits: dict[tuple[int, int], tuple[float, float]] = {}

    def fit(place):
        """How much a drawing from there would look like this one, and how much of the outline alone agrees."""
        if place not in fits:
            seen = turned(vertices, *place)
            low, high = seen.min(axis=0), seen.max(axis=0)
            at = np.column_stack([(seen[:, 0] - low[0]) / (high[0] - low[0]) * (wide - 1), (high[1] - seen[:, 1]) / (high[1] - low[1]) * (tall - 1)])
            near, ids, inner = _first_hit(at, seen[:, 2], faces, (tall, wide))
            body = np.isfinite(near)
            # Both outlines fill the picture. The wrong proportions count against a place.
            shape = (high[0] - low[0]) / (high[1] - low[1]) * image.height / image.width
            outline = float((drawn & body).sum() / max(1, (drawn | body).sum())) * min(shape, 1 / shape)
            normal = np.zeros((tall, wide, 3))
            normal[body] = np.einsum("ij,ijk->ik", inner[body].astype(float), turned(facing, *place)[faces[ids[body]]])
            a, b = (x[drawn & body] - x[drawn & body].mean() for x in (ink, _steps(normal))) if (drawn & body).any() else (np.zeros(1),) * 2
            fits[place] = outline * (1 + max(0.0, float(a @ b) / max(1e-9, float(np.sqrt((a @ a) * (b @ b)))))), outline
        return fits[place][0]

    straight = (0, 0)
    best = max(((turn, tilt) for tilt in TILTS for turn in (BESIDE if wide else TURNS)), key=fit)
    if fit(best) <= 1.03 * fit(straight):
        return straight, round(fits[straight][1], 4)
    for step in (STEP // 2, STEP // 4):
        around = [(best[0] + a * step, max(0, best[1] + b * step)) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        best = max([best, *around], key=fit)
    return best, round(fits[best][1], 4)


def _view(vertices, faces, facing, image, turn, mirrored, tilt=0.0, outline=None, exact=False):
    """What one drawing says about every vertex. `outline` holds the vertices it was drawn around, if they are not these.
    An `exact` drawing was painted on this mesh, so it is right wherever the mesh is seen."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    from .appearance_audit import _first_hit

    rgba = np.asarray(image.convert("RGBA"), np.float32)
    if mirrored:
        rgba = rgba[:, ::-1]
    h, w = rgba.shape[:2]
    x, y, depth = turned(vertices, turn, tilt).T
    around = turned(vertices if outline is None else outline, turn, tilt)
    (low, y0, _), (high, y1, _) = around.min(axis=0), around.max(axis=0)
    px = (x - low) / (high - low) * (w - 1)
    py = (y1 - y) / (y1 - y0) * (h - 1)
    nearest, ids, _ = _first_hit(np.column_stack([px, py]), depth, faces, (h, w))
    drawn = rgba[:, :, 3] >= 200
    body = np.isfinite(nearest)
    overlap = float((drawn & body).sum() / max(1, (drawn | body).sum()))
    # The rim of a drawing carries backdrop light, so paint starts a few pixels inside it.
    inside = binary_erosion(drawn, iterations=max(2, round(0.004 * h)))
    if not inside.any():
        raise ValueError("the drawing is empty")
    seen = depth >= nearest[np.clip(np.rint(py).astype(int), 0, h - 1), np.clip(np.rint(px).astype(int), 0, w - 1)] - 0.012 * (y1 - y0)
    facing = np.clip((turned(facing, turn, tilt)[:, 2] - 0.12) / 0.5, 0, 1)
    cover = _sample(inside[:, :, None].astype(float), px, py)[:, 0]
    rows, columns = distance_transform_edt(~inside, return_distances=False, return_indices=True)
    grown = rgba[rows, columns, :3]
    shown = None
    if exact and tilt:
        # A view from above is the one the camera has. It is right for every triangle it sees, also at a flat angle and where
        # something stands in front of a part of it.
        corner = np.column_stack([x, y, depth])[faces]
        normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        shown = np.where(np.isin(np.arange(len(faces)), ids), 1 + np.abs(normal[:, 2]) / np.maximum(np.linalg.norm(normal, axis=1), 1e-12), 0)
    return _View(_sample(grown, px, py), facing * seen * cover, overlap, np.column_stack([px, py]), grown, shown)


def outline_fit(vertices, faces, image: Image.Image) -> float:
    """The share of both outlines that agrees where a drawing shows its model straight from the front, as upright bodies and equipment
    are drawn. Both fill the picture there, so the wrong proportions count against it."""
    wide, tall, _ = np.ptp(vertices, axis=0)
    shape = wide / tall * image.height / image.width
    return _view(vertices, faces, normals(vertices, faces), image, 0, False).overlap * min(shape, 1 / shape)


def _alike(vertices, faces, turn) -> float:
    """How much of the outline from the front and from another side is the same, at one scale."""
    from .appearance_audit import _first_hit

    tall = 160
    scale = (tall - 1) / np.ptp(vertices[:, 1])
    seen = [turned(vertices, t) * scale for t in (0, turn)]
    wide = int(np.ceil(max(np.ptp(s[:, 0]) for s in seen))) + 1
    front, side = (np.isfinite(_first_hit(np.column_stack([
        s[:, 0] - (s[:, 0].min() + s[:, 0].max()) / 2 + wide / 2, s[:, 1].max() - s[:, 1]]), s[:, 2], faces, (tall, wide))[0]) for s in seen)
    return float((front & side).sum() / max(1, (front | side).sum()))


def _spread(faces, colour, trust):
    """Let colour run along the surface into vertices no drawing shows. Observed paint stays as drawn."""
    from scipy.sparse import coo_matrix, diags

    n = len(colour)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    graph = coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n)).tocsr()
    graph.data[:] = 1
    graph = diags(1 / np.maximum(np.asarray(graph.sum(axis=1)).ravel(), 1)) @ graph
    hold = np.clip(trust / 0.5, 0, 1)[:, None]
    drawn = colour.copy()
    for _ in range(24):
        colour = hold * drawn + (1 - hold) * (graph @ colour)
    return colour


def paint(vertices, faces, drawings: dict[int | tuple[int, float], Image.Image], whole=None, front: tuple[int, int] = (0, 0), faces_to: float | None = None) -> Coat:
    """Texture a mesh that was reconstructed from the drawing at turn 0. Without a back, as on a sword, the front is used twice,
    and also on the sides of round things such as a mace or a lamp, which look the same from there. `front` is the place that
    drawing was made from, see `viewpoint`. `faces_to` is the turn a body faces whose left and right sides are alike: its
    drawing shows the other side too, as a mirror image from the mirrored place.

    A drawing is filed under its turn, or under its turn and tilt. The first ones show the `whole` model, of which this mesh
    may be a piece. One with a tilt was painted on this mesh."""
    from scipy.spatial import cKDTree

    facing = normals(vertices, faces)
    around, above = front
    views = [_view(vertices, faces, facing, drawings[0], around, False, above, whole)]
    report = {"front_overlap": round(views[0].overlap, 4)}
    if front != (0, 0):
        report["front_from"] = [around, above]
    if faces_to is not None:
        views.append(_view(vertices, faces, facing, drawings[0], 2 * faces_to - around, True, above, whole))
        report["mirrored_from"] = [2 * faces_to - around, above]
    elif 180 not in drawings:
        # The outline from the exact opposite side is the mirror image. Opposite to above is below.
        views.append(_view(vertices, faces, facing, drawings[0], around + 180, True, -above, whole))
        if whole is None and _alike(vertices, faces, 90) > ROUND:
            views += [_view(vertices, faces, facing, drawings[0], around + turn, turn < 0, above) for turn in (90, -90)]
    else:
        # A model sometimes draws the back as a mirror image. The body's own outline says which way it goes.
        options = [_view(vertices, faces, facing, drawings[180], 180, flip, outline=whole) for flip in (False, True)]
        flip = int(options[1].overlap > options[0].overlap + 0.004)
        views.append(options[flip])
        report.update(back_overlap=round(options[flip].overlap, 4), back_mirrored=bool(flip))
    for place, picture in drawings.items():
        turn, tilt = place if isinstance(place, tuple) else (place, 0.0)
        if tilt or turn % 180 or (faces_to is not None and isinstance(place, tuple)):
            views.append(_view(vertices, faces, facing, picture, turn, False, tilt, None if tilt else whole, exact=True))
    colour = sum(v.colour * v.trust[:, None] for v in views)
    total = sum(v.trust for v in views)
    known = total > 0.25
    # How much of a mesh a drawing shows says little: a cart hides most of itself. The outline tells whether they belong together.
    if views[0].overlap < FITS or not known.any():
        raise ValueError(f"less than half of the outline of the drawing fits the model ({views[0].overlap:.2f}). Run program sculpt again, with another seed if it stays")
    colour[known] /= total[known, None]
    if not known.all():
        near, index = cKDTree(vertices[known]).query(vertices[~known], k=min(6, int(known.sum())))
        near, index = near.reshape(len(near), -1), index.reshape(len(index), -1)
        weight = 1 / np.maximum(near, 1e-5) ** 2
        colour[~known] = np.einsum("ij,ijk->ik", weight / weight.sum(axis=1, keepdims=True), colour[known][index])
    colour = np.clip(_spread(faces, colour, total), 0, 255)
    report["painted_fraction"] = round(float(known.mean()), 4)
    return _atlas(vertices, faces, views, colour, report)


def _cells(image, three, left, rows):
    """Store the colours at the corners of triangles in small cells of a picture, from column `left` on. Returns the pixels of the corners."""
    i, j = np.divmod(np.arange(len(three)), rows)
    origin = np.column_stack([left + i * CELL, j * CELL])
    y, x = np.mgrid[0:CELL, 0:CELL]
    a, b = x / (CELL - 2), y / (CELL - 2)
    block = np.clip(three[:, 0, None, None] * (1 - a - b)[None, ..., None] + three[:, 1, None, None] * a[None, ..., None]
                    + three[:, 2, None, None] * b[None, ..., None], 0, 255)
    # Beyond its own corners a cell repeats its nearest colour instead of running past it.
    low, high = three.min(axis=1)[:, None, None], three.max(axis=1)[:, None, None]
    image[origin[:, 1, None, None] + y, origin[:, 0, None, None] + x] = np.clip(block, low, high)
    return origin[:, None] + np.array([(0.5, 0.5), (CELL - 1.5, 0.5), (0.5, CELL - 1.5)])


def added(coat: Coat, first: int, faces, colour, shine=None) -> Coat:
    """A coat that goes on over more triangles. Their points come after the `first` ones and have a colour each. `shine` is their gloss,
    where the coat has any, or else they shine as the rest of the figure does."""
    old = np.asarray(coat.image.convert("RGB"), np.float32)
    height, width = old.shape[:2]
    rows = height // CELL
    more = int(np.ceil(len(faces) / rows)) * CELL
    image = np.zeros((height, width + more, 3), np.float32)
    image[:, :width] = old
    spots = _cells(image, colour[faces], width, rows).reshape(-1, 2) / (width + more, height)
    gloss = coat.gloss
    if gloss:
        gloss = gloss.convert("RGB").resize((width, height))
        shine = np.median(np.asarray(gloss).reshape(-1, 3), axis=0) if shine is None else shine
        wide = Image.new("RGB", (width + more, height), tuple(int(v) for v in shine))
        wide.paste(gloss, (0, 0))
        gloss = wide
    return replace(
        coat, source=np.concatenate([coat.source, first + faces.ravel()]), faces=np.concatenate([coat.faces, len(coat.source) + np.arange(faces.size).reshape(-1, 3)]),
        uv=np.concatenate([coat.uv * (width / (width + more), 1), spots]), image=Image.fromarray(np.rint(image).astype(np.uint8)), gloss=gloss,
        report={**coat.report, "texture": [width + more, height]})


def _atlas(vertices, faces, views, colour, report):
    trust = np.stack([v.trust[faces].min(axis=1) if v.shown is None else v.shown for v in views])
    best = trust.argmax(axis=0)
    drawn = trust.max(axis=0) > 0.3
    heights = [v.picture.shape[0] for v in views]
    widths = [v.picture.shape[1] for v in views]
    blank = np.flatnonzero(~drawn)
    height = max(256, *heights)
    # Neighbouring triangles get neighbouring cells, so a blurred lookup still reads a related colour.
    centre = vertices[faces[blank]].mean(axis=1)
    order = np.lexsort((np.arctan2(centre[:, 2], centre[:, 0]), np.floor(centre[:, 1] / max(1e-9, np.ptp(vertices[:, 1])) * 64))) if len(blank) else blank
    blank = blank[order]
    rows = height // CELL
    columns = int(np.ceil(len(blank) / rows))
    width = sum(widths) + columns * CELL
    image = np.zeros((height, width, 3), np.float32)
    source, corner, uv, count = [], np.zeros_like(faces), [], 0
    left = 0
    for k, view in enumerate(views):
        h, w = view.picture.shape[:2]
        image[:h, left:left + w] = view.picture
        image[h:, left:left + w] = view.picture[-1:]
        mine = drawn & (best == k)
        used, inverse = np.unique(faces[mine], return_inverse=True)
        corner[mine] = inverse.reshape(-1, 3) + count
        source.append(used)
        uv.append((view.at[used] + 0.5 + (left, 0)) / (width, height))
        count += len(used)
        left += w
    if len(blank):
        corner[blank] = np.arange(3 * len(blank)).reshape(-1, 3) + count
        source.append(faces[blank].ravel())
        uv.append((_cells(image, colour[faces[blank]], left, rows) / (width, height)).reshape(-1, 2))
    source = np.concatenate(source)
    report = {**report, "drawn_faces": round(float(drawn.mean()), 4), "texture": [width, height]}
    return Coat(source, corner, np.concatenate(uv), Image.fromarray(np.rint(image).astype(np.uint8)), report, drawn=sum(widths))


def textures(coat: Coat, glow=None) -> tuple[bytes, bytes | None, bytes | None]:
    """The colours of a coat as a file, what of them gives light of its own, and its gloss."""
    from .toning import shine

    def file(image):
        stream = io.BytesIO()
        image.save(stream, "PNG")
        return stream.getvalue()

    light = shine(coat.image, glow)
    return file(coat.image), file(light) if light and light.getbbox() else None, file(coat.gloss) if coat.gloss else None


def paint_mesh(scene, node, vertices, coat: Coat, extra=None, name=None, glow=None, files=None):
    """Attach a painted mesh to a node and return its index, so copies can share it. `files` are its `textures` if they are made already."""
    colour, light, gloss = files or textures(coat, glow)
    texture = scene.image(colour, "image/png")
    owner = scene.doc["nodes"][scene.ids[node]]["extras"]["part_id"]
    index = len(scene.doc["meshes"])
    scene.bindings[owner].append({"node": node, "mesh": index, "primitive": 0, "finish": "painted"})
    scene.doc["nodes"][scene.ids[node]]["mesh"] = index
    finish = {"name": name or node + "_paint", "pbrMetallicRoughness": {
        "baseColorTexture": {"index": texture}, "metallicFactor": 0.0, "roughnessFactor": 0.75}}
    if gloss:
        finish["pbrMetallicRoughness"].update(metallicRoughnessTexture={"index": scene.image(gloss, "image/png")}, metallicFactor=1.0, roughnessFactor=1.0)
    if light:
        # The factor stops at one. Brighter light needs the strength extension.
        finish.update(emissiveTexture={"index": scene.image(light, "image/png")}, emissiveFactor=[1.0, 1.0, 1.0],
                      extensions={"KHR_materials_emissive_strength": {"emissiveStrength": glow.strength}})
        used = scene.doc.setdefault("extensionsUsed", [])
        if "KHR_materials_emissive_strength" not in used:
            used.append("KHR_materials_emissive_strength")
    scene.doc["materials"].append(finish)
    scene.doc["meshes"].append({"name": node, "primitives": [{
        "attributes": {
            "POSITION": scene.store(vertices[coat.source], "VEC3", 34962), "NORMAL": scene.store(_shared_normals(vertices, coat), "VEC3", 34962),
            "TEXCOORD_0": scene.store(coat.uv, "VEC2", 34962), **(extra or {}),
        },
        "indices": scene.store(coat.faces.ravel(), "SCALAR", 34963, 5125), "material": len(scene.doc["materials"]) - 1, "extras": {"part_id": owner},
    }]})
    return index


def _shared_normals(vertices, coat):
    """Smooth normals across the corners that the texture split."""
    return normals(vertices, coat.source[coat.faces])[coat.source]
