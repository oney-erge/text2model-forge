"""A prop made on its own: where it is held, which way it points, and how big it is beside its owner.

A character drawn with its sword gives one fused surface, and the sword has to be guessed back out of it (plan, 18 December:
the parts are lost). A prop generated alone is a clean mesh in no particular pose; before it can ride a hand's socket it
needs a grip point and a grip direction (``assembly.place_prop`` takes them) and a size relative to the body.

The shape says where the hand goes, by the kind of thing it is:

* a **blade** (sword, dagger) is held on the short side of its guard, its widest cross-section;
* a **hafted** weapon (axe, mace, hammer, club) is held low on the haft, the long side of its head;
* a **pole** (staff, spear) is held a little below its middle, head up;
* a **bow** is held at its middle;
* a **shield** is strapped at the centre of its back, its face pointing away from the arm.

Numpy only."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .biped_landmarks import _open, _to_blender

KINDS = ("blade", "hafted", "pole", "bow", "shield")
_WORDS = {"blade": ("sword", "dagger", "knife", "sabre", "saber", "rapier", "katana", "scimitar", "blade", "cutlass"),
          "hafted": ("axe", "mace", "hammer", "club", "maul", "pick", "flail", "wand", "torch"),
          "pole": ("staff", "spear", "lance", "halberd", "pike", "trident", "polearm", "scythe"),
          "bow": ("bow", "crossbow"),
          "shield": ("shield", "buckler")}
# The prop's longest side as a share of its owner's height. A word in the brief can override it (two-handed, long, small).
LENGTH = {"dagger": 0.22, "knife": 0.18, "sword": 0.55, "longsword": 0.62, "greatsword": 0.78, "axe": 0.45, "mace": 0.40, "hammer": 0.45,
          "club": 0.42, "wand": 0.20, "torch": 0.30, "staff": 0.95, "spear": 1.10, "halberd": 1.15, "bow": 0.70, "crossbow": 0.40,
          "shield": 0.38, "buckler": 0.24}
_DEFAULT_LENGTH = {"blade": 0.55, "hafted": 0.45, "pole": 0.95, "bow": 0.70, "shield": 0.38}
BINS = 24


_NOT_PROPS = ("elbow", "rainbow")      # words that end like a prop's name and are not one


def prop_word(word: str) -> str | None:
    """The prop a single word names ("longswords" -> "sword", "axes" -> "axe"), or None ("elbow" is not a bow)."""
    token = word.lower().strip(".,;:!?()'\"")
    for stem in (token, token.removesuffix("s"), token.removesuffix("es")):
        if stem in _NOT_PROPS:
            return None
        for kind in ("shield", "bow", "pole", "hafted", "blade"):
            for name in _WORDS[kind]:
                if stem.endswith(name):
                    return name
    return None


def kind_of(description: str) -> str | None:
    """The kind of prop a description names ("a rusty longsword" -> blade), or None."""
    names = {prop_word(word) for word in description.lower().replace("-", " ").split()} - {None}
    for kind in ("shield", "bow", "pole", "hafted", "blade"):          # "crossbow" before "bow" is the same kind; a "sword staff" is a pole
        if names & set(_WORDS[kind]):
            return kind
    return None


# What a made prop of each kind can be, as its second-longest side over its longest (and third over longest for thickness):
# loose limits that catch only a thing that is plainly not its kind. Measured on the props made so far: real swords 0.23 to
# 0.30 wide for their length, a flat plate delivered as a longsword 0.74, shields 0.96 to 0.98, axe 0.42, bows 0.36 to 0.38,
# a headed staff 0.59 (19 December). (min width, max width, max thickness)
_SHAPE_LIMITS = {"blade": (0.0, 0.45, 0.20), "hafted": (0.0, 0.75, 0.40), "pole": (0.0, 0.75, 0.40),
                 "bow": (0.0, 0.60, 0.35), "shield": (0.60, 1.0, 0.65)}


def kind_fit(vertices: np.ndarray, kind: str) -> tuple[bool, str]:
    """Whether a made prop's proportions can be those of its kind, and why not."""
    centred = vertices - vertices.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    long, wide, thick = sorted(np.ptp(centred @ axes.T, axis=0), reverse=True)
    low, high, slab = _SHAPE_LIMITS[kind]
    width, depth = wide / long, thick / long
    if width > high:
        return False, f"a {kind} is long and narrow; this one is {width:.2f} as wide as it is long"
    if width < low:
        return False, f"a {kind} is broad; this one is {width:.2f} as wide as it is long"
    if depth > slab:
        return False, f"a {kind} is flat; this one is {depth:.2f} as thick as it is long"
    return True, ""


def length_of(description: str, kind: str) -> float:
    """The prop's longest side as a share of its owner's height."""
    text = description.lower().replace("-", " ")
    length = next((value for name, value in sorted(LENGTH.items(), key=lambda item: -len(item[0])) if name in text), _DEFAULT_LENGTH[kind])
    if "two handed" in text or "great" in text.split():
        length *= 1.3
    if any(word in text.split() for word in ("small", "short", "little")):
        length *= 0.8
    return float(length)


def read(path: Path, *, colours: bool = False):
    """A made prop's vertices (Blender's frame) and triangles, from its GLB; with ``colours``, also each vertex's paint
    (RGB, 0 to 1, from ``COLOR_0``; grey where the file has none)."""
    document, accessor = _open(Path(path))
    vertices, faces, paint, base = [], [], [], 0
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            attributes = primitive["attributes"]
            v = accessor(attributes["POSITION"]).astype(np.float64)
            vertices.append(v)
            faces.append(accessor(primitive["indices"]).reshape(-1, 3).astype(np.int64) + base)
            if "COLOR_0" in attributes:
                spec = document["accessors"][attributes["COLOR_0"]]
                values = accessor(attributes["COLOR_0"]).astype(np.float64)[:, :3]
                if spec["componentType"] != 5126:                     # a normalized integer type
                    values /= {5121: 255.0, 5123: 65535.0}[spec["componentType"]]
                paint.append(values)
            else:
                paint.append(np.full((len(v), 3), 0.5))
            base += len(v)
    points, corners = np.concatenate(vertices), np.concatenate(faces)
    # A delivered file writes a vertex once per face corner (a sword came as 12,700 vertices in groups of four): corners at
    # one place are one vertex, or nothing is connected to anything.
    size = float(np.ptp(points, axis=0).max()) or 1.0
    _, first, inverse = np.unique(np.round(points / (size * 1e-6)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    corners = inverse.ravel()[corners]
    corners = corners[(corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2]) & (corners[:, 2] != corners[:, 0])]
    if colours:
        return _to_blender(points[first]), corners, np.concatenate(paint)[first]
    return _to_blender(points[first]), corners


def _axes(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = vertices.mean(axis=0)
    _, _, directions = np.linalg.svd(vertices - centre, full_matrices=False)
    return centre, directions                                       # rows: longest, middle, thinnest


def _profile(vertices: np.ndarray, centre: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """How thick the prop is along its long axis: the far reach from the axis in each of BINS slices."""
    along = (vertices - centre) @ axis
    off = np.linalg.norm((vertices - centre) - np.outer(along, axis), axis=1)
    low, high = float(along.min()), float(along.max())
    index = np.clip(((along - low) / max(high - low, 1e-12) * BINS).astype(int), 0, BINS - 1)
    radius = np.array([np.percentile(off[index == k], 90) if (index == k).any() else 0.0 for k in range(BINS)])
    return along, radius, low, high


def main_piece(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The vertices of the largest connected piece. A generated prop can carry a stray fragment (a staff's, a body length
    away, made the finder point it the wrong way, 18 December); it is not what is held."""
    parent = np.arange(len(vertices))

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for face in np.asarray(faces, dtype=np.int64):
        root = find(int(face[0]))
        for v in face[1:]:
            other = find(int(v))
            if other != root:
                parent[other] = root
    roots = np.array([find(v) for v in range(len(vertices))])
    used = np.zeros(len(vertices), dtype=bool)
    used[np.asarray(faces, dtype=np.int64).ravel()] = True
    names, counts = np.unique(roots[used], return_counts=True)
    return np.flatnonzero(used & (roots == names[counts.argmax()]))


def grip(vertices: np.ndarray, kind: str, faces: np.ndarray | None = None) -> dict:
    """Where a prop is held: {point, axis, across, length}. ``point`` is on the prop, ``axis`` is the unit direction the prop
    runs from the hand (toward the blade, the head, the top, or out of a shield's face), ``across`` a unit direction square
    to it (a shield's long side, for its strap), ``length`` the prop's longest side. With ``faces``, only the largest
    connected piece is read."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind of prop {kind!r}; one of {KINDS}")
    vertices = np.asarray(vertices, dtype=np.float64)
    if faces is not None and len(faces):
        vertices = vertices[main_piece(vertices, faces)]
    centre, (longest, middle, thinnest) = _axes(vertices)
    along, radius, low, high = _profile(vertices, centre, longest)
    length = high - low
    at = lambda share: centre + (low + share * length) * longest     # noqa: E731  a point on the long axis
    if kind == "shield":
        depth = (vertices - centre) @ thinnest
        reach = np.linalg.norm((vertices - centre) - np.outer(depth, thinnest), axis=1)
        middle_part = reach < 0.35 * reach.max()
        # The face bulges toward whoever it is shown to: the middle sits farther out than the rim on that side.
        outward = thinnest if depth[middle_part].mean() >= depth[~middle_part].mean() else -thinnest
        back = float(((vertices - centre) @ outward)[middle_part].min())
        return {"point": centre + back * outward, "axis": outward, "across": longest, "length": float(length)}
    if kind == "bow":
        return {"point": at(0.5), "axis": longest, "across": middle, "length": float(length)}
    widest = int(np.argmax(radius))
    share = (widest + 0.5) / BINS                                    # where the guard or the head sits along the prop
    toward_high = share < 0.5                                        # the long side is the one beyond the widest slice
    if kind == "blade":
        # A guard stands out from the blade and sits off the middle: a dagger's is a third of the way along (the first
        # rule here asked for the outer 30% and held a dagger by its tip, 18 December).
        guard = radius[widest] >= 1.5 * np.median(radius[radius > 0]) and abs(share - 0.5) > 0.08
        if not guard:                                                # no guard: the handle is the thinner end
            ends = radius[: BINS // 5].mean(), radius[-(BINS // 5):].mean()
            toward_high = ends[0] <= ends[1]
            point = at(0.08 if toward_high else 0.92)
        else:
            point = at(share / 2 if toward_high else (1 + share) / 2)   # halfway between the guard and the pommel
    elif kind == "hafted":
        # The head is the widest slice; the haft is the long side behind it. Held 30% of the way up the haft from its butt.
        toward_high = share >= 0.5
        point = at(0.3 * share if toward_high else 1 - 0.3 * (1 - share))
    else:                                                           # pole: a little below the middle, the head (widest) up
        toward_high = share >= 0.5
        point = at(0.45 if toward_high else 0.55)
    return {"point": point, "axis": longest if toward_high else -longest, "across": middle, "length": float(length)}


def fitted(vertices: np.ndarray, kind: str, description: str, body_height: float,
           faces: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """The prop sized for its owner and moved so its grip is the origin and it runs along +Y, as the motion step's grip
    socket expects (``retarget_humanoid_motion._create_club``): (vertices, {scale, length_h, kind})."""
    vertices = np.asarray(vertices, dtype=np.float64)
    held = grip(vertices, kind, faces)
    scale = length_of(description, kind) * body_height / max(held["length"], 1e-9)
    y = held["axis"]
    x = held["across"] - (held["across"] @ y) * y
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    local = (vertices - held["point"]) @ np.stack([x, y, z], axis=1) * scale
    return local, {"scale": float(scale), "length_h": length_of(description, kind), "kind": kind}


def placement(path: Path, description: str, body_height: float, target: Path) -> dict:
    """A made prop, ready for a character's grip socket: its largest piece, sized for its owner, the grip at the origin
    and the prop along +Y (as the motion step authors its own sword, ``retarget_humanoid_motion._create_club``), with its
    paint. Written to ``target`` (.npz: vertices, faces, colours) and returned as {kind, length_h, scale, vertices, faces}.
    Raises ValueError when the description names no kind of prop this knows."""
    kind = kind_of(description)
    if kind is None:
        raise ValueError(f"no kind of prop is named in {description!r}")
    vertices, faces, paint = read(path, colours=True)
    keep = main_piece(vertices, faces)
    index = np.full(len(vertices), -1, dtype=np.int64)
    index[keep] = np.arange(len(keep))
    faces = index[faces]
    faces = faces[(faces >= 0).all(axis=1)]
    local, report = fitted(vertices[keep], kind, description, body_height)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, vertices=local.astype(np.float32), faces=faces.astype(np.int32), colours=paint[keep].astype(np.float32))
    return {**report, "vertices": int(len(keep)), "faces": int(len(faces)), "path": str(target)}

