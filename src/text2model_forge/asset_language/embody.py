"""Give a kit fighter a generated body and generated equipment.

The program keeps its slots, attack styles and timing. This module replaces the geometry: it measures
the joints of a body reconstructed in an A-pose, paints it with its front and back drawings, binds it
to the kit's joints and hands the result to the same motion solver. Lengths in metres, +Y up, +Z front.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from ..articulation.motion import dense_to_sparse
from ..articulation.skeletons import fit_template, template
from ..articulation.volume_weights import voxelize
from ..hashing import sha256_file, sha256_json
from ..settings import resolve_settings
from . import biped, combat, drape, folk, holding
from .armour import STEEL
from .folk import Build
from .kit_mesh import Scene
from .program import Piece, Program, Sculpt
from .projected_paint import Own, normals, paint, paint_mesh, turned
from .rig_import import BASIS
from .skin_import import solve_weights
from .toning import hold

SIDES = (("right", -1), ("left", 1))
BONES = ("body", "chest", "head", *(f"{part}_{side}" for side, _ in SIDES for part in ("arm", "forearm", "hand", "thigh", "shin", "foot")))
# The weight solver works on the humanoid template. Its finer spine folds into the kit's three trunk joints.
TEMPLATE = {
    "pelvis": "body", "spine_01": "body", "spine_02": "chest", "chest": "chest", "neck": "head", "head": "head",
    "clavicle": "chest", "upper_arm": "arm", "lower_arm": "forearm", "hand": "hand", "thigh": "thigh", "calf": "shin", "foot": "foot",
}
# Slots a generated prop can fill and the joint that carries it.
PROPS = {"weapon": "hand_right", "offhand": "hand_left", "bow": "hand_left", "shield": "forearm_left"}
GRIP = combat._r(np.pi / 2 - 0.35, 0)  # the hand's frame in the forearm's: a hanging fist holds a haft level, pointing forward
PALM = 0.055  # from the wrist to the middle of the fist, as a share of the height
MOUNT = 1.06  # slope of a shield against the forearm that carries it
BEND, TWIST = np.radians(45), np.radians(55)  # how far a fist follows its weapon
FIST = 0.035  # how far a closed fist reaches around its middle, as a share of the height


@dataclass(frozen=True)
class Joints:
    """Measured on the body in metres and made symmetric. `landmark` lines correct them as fractions of the height."""

    height: float
    hip: float
    hips: float
    ankle: tuple[float, float, float]  # out, up, forward
    chest: float
    shoulder: tuple[float, float, float]
    wrist: tuple[float, float, float]
    neck: tuple[float, float]  # up, forward


def _load(path: Path):
    """The shape of a part without its crumbs."""
    return _made(path)[:2]


def _made(path: Path):
    """A part as its generator made it: points, triangles, and its own surface if it brought one."""
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    own = own_surface(mesh)
    # A picture cuts its surface into many pieces, which are one body all the same.
    mesh.merge_vertices(**({"merge_tex": True, "merge_norm": True} if own else {}))
    vertices, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    # Reconstruction leaves crumbs that belong to nothing.
    label = _near(vertices, faces) if own else _joined(len(vertices), faces)
    keep = np.isin(label, _belonging(vertices, faces, label, _drawn(path.parent, vertices, faces)))[faces].all(axis=1)
    used, inverse = np.unique(faces[keep], return_inverse=True)
    return vertices[used], inverse.reshape(-1, 3), replace(own, uv=own.uv[keep]) if own else None


def own_surface(mesh) -> Own | None:
    """The picture a generator painted on its mesh, with its gloss. Most of them make only the shape."""
    material, uv = getattr(mesh.visual, "material", None), getattr(mesh.visual, "uv", None)
    image = getattr(material, "baseColorTexture", None)
    if image is None or uv is None:
        return None
    gloss = getattr(material, "metallicRoughnessTexture", None)
    # This library counts a picture from its bottom, and a GLB from its top.
    return Own(np.column_stack([uv[:, 0], 1 - uv[:, 1]])[mesh.faces], image.convert("RGB"), gloss.convert("RGB") if gloss else None)


def _joined(count, faces):
    """The piece of every point, where pieces share no triangle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    return connected_components(coo_matrix((np.ones(len(edges)), edges.T), shape=(count, count)), directed=False)[1]


def _near(vertices, faces, cells=256):
    """The piece of every point, where pieces have air between them. A detailed surface comes as many shells that lie against each other."""
    from scipy.ndimage import label

    low = vertices.min(axis=0)
    at = np.floor((vertices - low) / (np.ptp(vertices, axis=0).max() / cells)).astype(int)
    filled = np.zeros(at.max(axis=0) + 1, bool)
    filled[tuple(at.T)] = True
    lump, count = label(filled, np.ones((3, 3, 3)))
    lump = lump[tuple(at.T)] - 1
    # A triangle longer than a cell joins what it reaches.
    return _joined(count, lump[faces])[lump]


def stand_in(vertices, faces, cells=192):
    """A closed and simple copy of a body. A surface of many shells has holes and seams that weights must not notice, so they
    are worked out here and the real surface follows."""
    grid = voxelize(vertices, faces, cells, close=1)
    solid, quads = np.pad(grid["solid"], 1), []
    for axis in range(3):
        along, across = (axis + 1) % 3, (axis + 2) % 3
        for ahead in (0, 1):
            # A side of a filled cell with air behind it.
            here = np.argwhere(solid & ~np.roll(solid, -1 if ahead else 1, axis))
            corner = np.repeat(here[:, None], 4, axis=1)
            corner[:, :, axis] += ahead
            corner[:, [1, 2], along] += 1
            corner[:, [2, 3], across] += 1
            quads.append(corner if ahead else corner[:, ::-1])
    quads = np.concatenate(quads)
    flat = np.ravel_multi_index(quads.reshape(-1, 3).T, np.array(solid.shape) + 1)
    used, inverse = np.unique(flat, return_inverse=True)
    points = np.column_stack(np.unravel_index(used, np.array(solid.shape) + 1)).astype(float)
    quad = inverse.reshape(-1, 4)
    triangles = np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
    # Without its steps it faces where the body faces.
    from scipy.sparse import coo_matrix, diags

    ends = np.concatenate([quad[:, [0, 1]], quad[:, [1, 2]], quad[:, [2, 3]], quad[:, [3, 0]]])
    graph = coo_matrix((np.ones(2 * len(ends)), (np.r_[ends[:, 0], ends[:, 1]], np.r_[ends[:, 1], ends[:, 0]])), shape=(len(points),) * 2).tocsr()
    graph.data[:] = 1
    graph = diags(1 / np.asarray(graph.sum(axis=1)).ravel()) @ graph
    for _ in range(6):
        points = (points + graph @ points) / 2
    return grid["origin"] + (points - 1) * grid["size"], triangles


def followed(points, facing, joints, weights, to, towards):
    """Bones and weights for the points `to` beside a skinned surface: those of the nearest points that face the same way, so a sleeve
    does not follow the ribs."""
    from scipy.spatial import cKDTree

    far, near = cKDTree(points).query(to, k=12)
    alike = np.einsum("ijk,ik->ij", facing[near], towards) > 0.3
    alike[~alike.any(axis=1)] = True
    share = alike / np.maximum(far, 1e-6) ** 2
    share /= share.sum(axis=1, keepdims=True)
    full = np.zeros((len(to), int(joints.max()) + 1))
    rows = np.repeat(np.arange(len(to)), near.shape[1] * 4)
    np.add.at(full, (rows, joints[near].reshape(-1)), (weights[near] * share[..., None]).reshape(-1))
    best = np.argsort(-full, axis=1, kind="stable")[:, :4]
    if best.shape[1] < 4:
        best = np.pad(best, ((0, 0), (0, 4 - best.shape[1])))
        kept = np.take_along_axis(full, best, axis=1) * (np.arange(4) < full.shape[1])
    else:
        kept = np.take_along_axis(full, best, axis=1)
    return best.astype(np.uint16), kept / kept.sum(axis=1, keepdims=True)


def bound(solve, vertices, faces, own: Own | None):
    """Bones and weights of a body. `solve` works them out for a clean surface."""
    if own is None:
        return solve(vertices, faces)
    points, triangles = stand_in(vertices, faces)
    order, weights, report = solve(points, triangles)
    order, weights = followed(points, normals(points, triangles), order, weights, vertices, normals(vertices, faces))
    return order, weights, {**report, "stand_in_triangles": len(triangles)}


def _drawn(folder: Path, vertices, faces):
    """Which points the drawings of a part show. All of them if there is no drawing."""
    from .appearance_audit import _first_hit

    turns = [turn for name, turn in TURNS.items() if (folder / f"{name}.png").is_file()]
    shown = np.full(len(vertices), not turns)
    for turn in turns:
        seen = turned(vertices, turn)
        spots = (seen[:, :2] - seen[:, :2].min(axis=0)) * 255 / np.ptp(seen[:, :2], axis=0).max()
        ids = _first_hit(spots, seen[:, 2], faces, (256, 256))[1]
        shown[faces[ids[ids >= 0]]] = True
    return shown


def _belonging(vertices, faces, label, drawn):
    """The pieces that are part of the thing. A small one that floats further away than it is long is not, and it would move
    the thing out of the hand, which is placed by its outline. Neither is one that touches nothing and that no drawing shows,
    such as a hook in the air behind a shield."""
    from scipy.spatial import cKDTree

    size = np.bincount(label)
    touch = np.median(np.linalg.norm(vertices[faces[:, 0]] - vertices[faces[:, 1]], axis=1))
    order = np.argsort(-size)
    kept = [order[0]]
    for piece in order[1:]:
        if size[piece] < 0.004 * size[order[0]]:
            break
        own = vertices[label == piece]
        gap = cKDTree(vertices[np.isin(label, kept)]).query(own)[0].min()
        if gap < (np.linalg.norm(np.ptp(own, axis=0)) if drawn[label == piece].any() else touch):
            kept.append(piece)
    return kept


def _slices(grid):
    """Connected cross-sections of the solid body, from the floor up: (height, [(area, centre x, centre z, left, right)])."""
    from scipy.ndimage import label

    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    rows = []
    for j in range(solid.shape[1]):
        marks, count = label(solid[:, j, :])
        parts = []
        for k in range(1, count + 1):
            i, z = np.nonzero(marks == k)
            if len(i) < 6:
                continue
            x = origin[0] + (i + 0.5) * size
            parts.append((len(i), float(x.mean()), float((origin[2] + (z + 0.5) * size).mean()), float(x.min()), float(x.max())))
        rows.append((float(origin[1] + (j + 0.5) * size), parts))
    return rows


def _shoulder(grid, axis, height, armpit, line):
    """The joint inside the shoulder: (out, up).

    Armour hides the armpit, so the place where an arm leaves the trunk says little about its joint. The top of the
    shoulder is always in view. `line` gives the arm's distance from the axis at a height, continued upwards."""
    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    seen = solid.any(axis=2)
    xs, ys = (origin[k] + (np.arange(seen.shape[k]) + 0.5) * size for k in (0, 1))
    first = int(np.searchsorted(ys, armpit))
    halves = []
    for j in range(first, int(np.searchsorted(ys, 0.9 * height))):
        filled = xs[seen[:, j]] - axis
        if len(filled):
            # A quiver or a banner sticks out on one side only.
            halves.append(min(-filled.min(), filled.max()))
    wide = float(np.quantile(halves, 0.8)) if halves else 0.25 * height
    out = 0.64 * wide
    tops = []
    for s in (-1, 1):
        for x in np.linspace(0.9, 1.1, 5) * out:
            column = seen[int(np.clip((axis + s * x - origin[0]) / size, 0, len(xs) - 1)), first:]
            # Below the shoulder there may be air between arm and trunk. Ears and horns hang above it with air between.
            start = int(np.argmax(column))
            above = np.flatnonzero(~column[start:])
            tops.append((s, ys[min(first + (start + int(above[0]) if len(above) else len(column)), len(ys) - 1)]))
    top = min(np.median([y for s, y in tops if s == side]) for side in (-1, 1))
    up = float(np.clip(top - 0.07 * height, armpit + 0.04 * height, 0.84 * height))
    return float(max(0.09 * height, min(out, line(up)))), up


def _fist(grid, axis, height, shoulder, wrist, s):
    """How much of the place where the fist of one side should be is filled, from 0 to 1."""
    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    top, end = (np.array([axis + s * x, y, z]) for x, y, z in (shoulder, wrist))
    centre, reach = end + 0.02 * height * (end - top) / np.linalg.norm(end - top), FIST * height
    at = np.floor((centre - origin) / size).astype(int)
    span = np.arange(-int(np.ceil(reach / size)) - 1, int(np.ceil(reach / size)) + 2)
    cells = at + np.stack(np.meshgrid(span, span, span, indexing="ij"), axis=-1).reshape(-1, 3)
    cells = cells[np.linalg.norm(origin + (cells + 0.5) * size - centre, axis=1) < reach]
    held = ((cells >= 0) & (cells < solid.shape)).all(axis=1)
    return float(solid[tuple(cells[held].T)].sum() / len(cells))


def measure(vertices, faces, height: float, hints: dict[str, tuple] | None = None, held: bool = False):
    """Stand the body on the floor at the given height and find its joints from its cross-sections.

    An A-pose keeps each arm clear of the trunk below the armpit. That separation, not a detector
    trained on people, locates the hands and shoulders, so it also reads goblins and ogres. A body that is to hold
    something (`held`) is refused when its hands are not where the arms should end.
    """
    v = vertices - vertices.min(axis=0)
    v = v * (height / v[:, 1].max())
    grid = voxelize(v, faces, 128, close=1)
    rows = _slices(grid)
    # Every slice through hands, hips or feet has its middle on the body's own axis. The median of them all ignores a
    # quiver or a horn. Counting vertices instead would lean towards the side with the finer mesh.
    spans = [(min(p[3] for p in parts) + max(p[4] for p in parts)) / 2 for _, parts in rows if parts]
    axis = float(np.median(spans))
    v[:, 0] -= axis
    rows = [(y, [(area, x - axis, z, left - axis, right - axis) for area, x, z, left, right in parts]) for y, parts in rows]
    arms = {}
    for side, s in SIDES:
        track = []
        for y, parts in rows:
            if not 0.18 * height < y < 0.85 * height or len(parts) < 2:
                continue
            outer = max(parts, key=lambda p: s * p[1])
            trunk = max(parts, key=lambda p: p[0])
            if outer is not trunk and s * outer[1] > 0.12 * height:
                track.append((y, outer[1], outer[2]))
        if len(track) < 6:
            raise ValueError(f"the {side} arm touches the body; draw it further away")
        # Keep the longest unbroken run far from the axis, so a leg, a pouch or a spike on the hip is not taken for a hand.
        track = np.array(track)
        breaks = np.flatnonzero((np.diff(track[:, 0]) > 0.03 * height) | (np.abs(np.diff(track[:, 1])) > 0.05 * height))
        runs = np.split(track, breaks + 1)
        arms[side] = max(runs, key=lambda run: len(run) * abs(run[:, 1].mean()))
    bottom = np.mean([run[0, 0] for run in arms.values()])
    armpit = np.mean([run[-1, 0] for run in arms.values()])

    def arm_at(y):
        points = [(abs(np.interp(y, run[:, 0], run[:, 1])), np.interp(y, run[:, 0], run[:, 2])) for run in arms.values()]
        return np.mean(points, axis=0)

    low, high = bottom + 0.25 * (armpit - bottom), bottom + 0.85 * (armpit - bottom)
    fist, inner = arm_at(low), arm_at(high)
    slope = (inner[0] - fist[0]) / max(1e-6, high - low)
    shoulder_x, shoulder_y = _shoulder(grid, axis, height, armpit, lambda y: inner[0] + slope * (y - high))
    # A closed fist takes about a fifth of the way from its lowest knuckle to the shoulder.
    wrist_y = bottom + 0.22 * (shoulder_y - bottom)
    wrist = arm_at(wrist_y)
    feet = []
    for y, parts in rows:
        if 0.05 * height < y < 0.16 * height:
            for s in (-1, 1):
                near = [p for p in parts if s * p[1] > 0.02 * height]
                if near:
                    best = max(near, key=lambda p: p[0])
                    feet.append((y, abs(best[1]), best[2]))
    if not feet:
        raise ValueError("no separate feet; draw the legs apart")
    feet = np.array(feet)
    ankle = (float(np.median(feet[:, 1])), 0.075 * height, float(np.median(feet[:, 2])))
    trunk = [max(parts, key=lambda p: p[0]) for y, parts in rows if 0.45 * height < y < 0.6 * height and parts]
    middle = float(np.median([p[2] for p in trunk]))
    # The neck is the narrowest slice just above the shoulders.
    neck_rows = [(max(parts, key=lambda p: p[0]), y) for y, parts in rows if shoulder_y + 0.02 * height < y < 0.93 * height and parts]
    widths = np.array([p[4] - p[3] for p, _ in neck_rows])
    ys = np.array([y for _, y in neck_rows])
    low = ys < shoulder_y + 0.06 * height
    if low.any():
        index = int(np.flatnonzero(low)[np.argmin(widths[low])])
        neck = (float(ys[index]), float(neck_rows[index][0][2]))
    else:
        neck = (0.8 * height, middle)
    found = Joints(
        height=height, hip=0.46 * height, hips=min(0.6 * ankle[0], 0.09 * height), ankle=ankle, chest=0.58 * height,
        shoulder=(float(shoulder_x), float(shoulder_y), float(inner[1])), wrist=(float(wrist[0]), float(wrist_y), float(wrist[1])), neck=neck,
    )
    if hints:
        unknown = set(hints) - set(Joints.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown landmarks: {', '.join(sorted(unknown))}")
        # Fractions of the height survive a change of size.
        shapes = {"ankle": 3, "shoulder": 3, "wrist": 3, "neck": 2}
        scaled = {k: tuple(height * x for x in ((out, up, front) if shapes[k] == 3 else (up, front))) if k in shapes else height * (out if k == "hips" else up)
                  for k, (out, up, front) in hints.items()}
        found = replace(found, **scaled)
    v[:, 2] -= middle
    # Both arms are taken to hang alike. One that is stretched out, or a scabbard taken for an arm, puts the hands into
    # the air, and what they hold floats beside the figure. A thin arm fills half of the place, a fist nearly all of it.
    if held:
        lost = [side for side, s in SIDES if _fist(grid, axis, height, found.shoulder, found.wrist, s) < 0.3]
        if lost:
            raise ValueError(f"no hand where the {' and the '.join(lost)} arm should end; draw both arms hanging alike, with nothing beside them")
    shift = lambda p: (p[0], p[1], p[2] - middle)  # noqa: E731
    return v, replace(found, ankle=shift(found.ankle), shoulder=shift(found.shoulder), wrist=shift(found.wrist), neck=(found.neck[0], found.neck[1] - middle))


# Skeleton


def _between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def build_for(joints: Joints, posture: Build) -> Build:
    """The kit's proportions for this body, with the posture of the shape its program names.

    Arms and legs are straight in an A-pose, so their middle joint is halfway."""
    arm = np.linalg.norm(np.subtract(joints.wrist, joints.shoulder))
    ankle = np.array([joints.ankle[0], joints.ankle[1], 0.0])
    leg = np.linalg.norm(ankle - (joints.hips, joints.hip, 0.0)) / 2
    return Build(
        # Standing has the legs a little closer together than the A-pose, so the hips sit slightly higher.
        hip=joints.ankle[1] + 2 * leg * 0.995, ankle=joints.ankle[1], leg=float(leg), hips=joints.hips,
        shoulder=(joints.shoulder[0], joints.shoulder[1] - joints.hip), upper=float(arm * 0.5), fore=float(arm * 0.5),
        palm=PALM * joints.height, neck=(0, joints.neck[0] - joints.hip, joints.neck[1]), step=0.9 * float(leg),
        lean=posture.lean, sway=posture.sway,
    )


def _skeleton(scene, joints: Joints, build: Build, grip=GRIP):
    """Kit joints for the body and the world transforms they have in the A-pose it was sculpted in."""
    rise = joints.chest - joints.hip
    scene.node("body", "body", at=(0, build.hip, 0))
    scene.node("chest", "body", "body", (0, rise, 0))
    scene.node("head", "head", "chest", (0, build.neck[1] - rise, build.neck[2]))
    bind = {"body": (np.array([0, joints.hip, 0.0]), np.eye(3))}
    bind["chest"] = (np.array([0, joints.chest, 0.0]), np.eye(3))
    bind["head"] = (np.array([0, joints.neck[0], joints.neck[1]]), np.eye(3))
    down = np.array([0, -1.0, 0])
    for side, s in SIDES:
        scene.node("thigh_" + side, "body", "body", (build.hips * s, 0, 0))
        scene.node("shin_" + side, "body", "thigh_" + side, (0, -build.leg, 0))
        scene.node("foot_" + side, "body", "shin_" + side, (0, -build.leg, 0))
        hip = np.array([s * joints.hips, joints.hip, 0.0])
        ankle = np.array([s * joints.ankle[0], joints.ankle[1], 0.0])
        turn = _between(down, ankle - hip)
        bind["thigh_" + side] = (hip, turn)
        bind["shin_" + side] = ((hip + ankle) / 2, turn)
        bind["foot_" + side] = (ankle, np.eye(3))
        x, y = build.shoulder
        scene.node("arm_" + side, "body", "chest", (x * s, y - rise, joints.shoulder[2]))
        scene.node("forearm_" + side, "body", "arm_" + side, (0, -build.upper, 0))
        scene.node("hand_" + side, "body", "forearm_" + side, (0, -build.fore, 0))
        top = np.array([s * joints.shoulder[0], joints.shoulder[1], joints.shoulder[2]])
        wrist = np.array([s * joints.wrist[0], joints.wrist[1], joints.wrist[2]])
        turn = _between(down, wrist - top)
        bind["arm_" + side] = (top, turn)
        bind["forearm_" + side] = ((top + wrist) / 2, turn)
        # A hanging fist holds a haft level, pointing forward. The kit's hand frame has that haft along +Y.
        bind["hand_" + side] = (wrist, turn @ grip)
    return bind


def _weights(vertices, faces, joints: Joints, bind, resolution=128, owner=None, free=()):
    """Bind with the forge's own volume solver, then fold its joints into the kit's. Where it is known whose arm a point is (`owner`,
    up to the height `free`), the body does not move with the arms, nor they with it."""
    at = {name: position for name, (position, _) in bind.items()}
    top = np.array([0, joints.shoulder[1], joints.shoulder[2]])
    marks = {
        "pelvis": at["body"], "spine_01": at["body"] + 0.3 * (top - at["body"]), "spine_02": at["chest"],
        "chest": at["chest"] + 0.5 * (top - at["chest"]), "neck": at["head"],
        "head": at["head"] + (0, 0.35 * (joints.height - joints.neck[0]), 0),
    }
    for side, _ in SIDES:
        s = side[0]
        shoulder = at["arm_" + side]
        marks.update({
            f"clavicle_{s}": (shoulder + top) / 2, f"upper_arm_{s}": shoulder, f"lower_arm_{s}": at["forearm_" + side],
            f"hand_{s}": at["hand_" + side], f"thigh_{s}": at["thigh_" + side], f"calf_{s}": at["shin_" + side], f"foot_{s}": at["foot_" + side],
        })
    rig, _ = fit_template(template("humanoid", "L1"), {k: BASIS @ np.asarray(v, float) for k, v in marks.items()},
                          source_sha256=hashlib.sha256(vertices.tobytes()).hexdigest(), family="humanoid", level="L1")
    method = "volume-local"
    try:
        dense, report = solve_weights(vertices @ BASIS.T, faces, rig, method=method, resolution=resolution)
    except ValueError as reason:
        # A sleeve or a fist that merges with the skirt leaves no surface to separate.
        method = "volume-taper"
        dense, report = solve_weights(vertices @ BASIS.T, faces, rig, method=method, resolution=resolution)
        report["arms_not_separated"] = str(reason)
    folded = np.zeros((len(vertices), len(BONES)))
    for column, joint in enumerate(rig.joints):
        base, _, side = joint.joint_id.rpartition("_")
        name = TEMPLATE.get(joint.joint_id) or TEMPLATE.get(base)
        if name is None:
            raise ValueError(f"no kit joint for {joint.joint_id}")
        if name not in BONES:
            name += "_right" if side == "r" else "_left"
        folded[:, BONES.index(name)] += dense[:, column]
    if owner is not None:
        from scipy.spatial import cKDTree

        limb = np.array([name.startswith(("arm_", "forearm_", "hand_")) for name in BONES])
        for mark, (side, _) in enumerate(SIDES, 1):
            u = np.clip((free[mark - 1] - vertices[:, 1]) / (0.06 * joints.height), 0, 1)
            fade = u * u * (3 - 2 * u)
            own = limb & np.array([name.endswith(side) for name in BONES])
            for points, strange in ((owner == mark, ~own), (owner == 0, own)):
                cleaned = folded * np.where(strange[None] & points[:, None], 1 - fade[:, None], 1.0)
                rest = cleaned.sum(axis=1)
                kept = rest > 1e-3
                folded = np.where(kept[:, None], cleaned / np.maximum(rest, 1e-9)[:, None], folded)
                # The part of a cloak right behind an arm knows only the arm. It moves with the cloak beside it.
                if (alone := points & ~kept).any() and (known := points & kept).any():
                    folded[alone] = folded[known][cKDTree(vertices[known]).query(vertices[alone])[1]]
    order, values = dense_to_sparse(folded, 4)
    return order, values, {"method": method, **report}


# Scene


GLIMPSE = 0.02  # as much of a front view may be lost to a cut: a far wall seen between two battlements
TURNS = {"front": 0, "back": 180, "left": 90, "right": -90}  # drawings of a part, and how far around it the camera stood


def depth(spec: Sculpt) -> float | None:
    """How far a part goes back before it is cut off, in heights of its model."""
    return round(spec.deep / spec.size, 4) if spec.deep else None


def _behind(vertices, faces, deep: float) -> float:
    """Where to cut a part off: `deep` heights behind its front, or behind everything the front shows if that is further back.
    A wall between two towers stands back from them and is still the middle of the gate."""
    from .appearance_audit import _first_hit

    low, high = vertices.min(axis=0), vertices.max(axis=0)
    height = high[1] - low[1]
    spots = (vertices[:, :2] - low[:2]) * 127 / height
    seen, _, _ = _first_hit(spots, vertices[:, 2], faces, (128, int(spots[:, 0].max()) + 1))
    return min(high[2] - deep * height, float(np.quantile(seen[np.isfinite(seen)], GLIMPSE)))


def _part(folder: Path, tone=None, deep: float | None = None):
    """A part with its paint. What lies further back than `deep` says is cut away, in a straight line."""
    whole, faces, own = _made(folder / "mesh.glb")
    if deep is None:
        return whole, faces, _painted(folder, whole, faces, tone, own=own)
    from trimesh.intersections import slice_faces_plane

    cut = {"plane_normal": (0, 0, 1), "plane_origin": (0, 0, _behind(whole, faces, deep))}
    if own:
        # Every corner has a point of its own here, so the cut finds its place on the picture too.
        vertices, faces, uv = slice_faces_plane(whole[faces].reshape(-1, 3), np.arange(faces.size).reshape(-1, 3), uv=own.uv.reshape(-1, 2), **cut)
        own = replace(own, uv=uv[faces])
        vertices, same = np.unique(vertices, axis=0, return_inverse=True)
        faces = same.reshape(-1)[faces]
    else:
        vertices, faces, _ = slice_faces_plane(whole, faces, **cut)
    return vertices, faces, _painted(folder, vertices, faces, tone, whole, deep, own)


def _painted(folder: Path, vertices, faces, tone, whole=None, deep: float | None = None, own: Own | None = None):
    """Paint a mesh with the drawings in its folder, held to the program's tone. The front drawing shows the `whole` model.
    A mesh that brought its `own` surface keeps that: it was made with the shape, all the way round."""
    receipt, front, faces_to = folder / "geometry.json", (0, 0), None
    if receipt.is_file() and (folder / "geometry.png").is_file():
        made = json.loads(receipt.read_text(encoding="utf-8"))
        if made["recipe"] != sha256_json([made["worker"], sha256_file(folder / "geometry.png"), made["parameters"]]):
            raise ValueError(f"the model of {folder.name} was made from an earlier drawing. Run program sculpt again")
        front, faces_to = tuple(made.get("drawn_from", front)), made.get("faces")
    if own:
        (image,), report = hold([own.image], tone)
        coat = replace(own, image=image.convert("RGB")).coat(faces)
        return replace(coat, report={**coat.report, **report})
    painted_on = folder / "sides.json"
    finished = json.loads(painted_on.read_text(encoding="utf-8")) if painted_on.is_file() else {}
    if finished and finished["mesh_sha256"] != sha256_file(folder / "mesh.glb"):
        raise ValueError(f"the sides of {folder.name} were painted on an earlier model. Run program sculpt again")
    if finished and finished.get("deep") != deep:
        raise ValueError(f"{folder.name} was painted before its depth changed. Run program sculpt again")
    drawings = {}
    for name, place in {**TURNS, **{name: tuple(place) for name, place in finished.get("views", {}).items()}}.items():
        if (folder / f"{name}.png").is_file():
            with Image.open(folder / f"{name}.png") as image:
                drawings[place] = image.convert("RGBA")
    held, report = hold(list(drawings.values()), tone)
    coat = paint(vertices, faces, dict(zip(drawings, held)), whole, front, faces_to)
    return replace(coat, report={**coat.report, **report})


def painted(folder: Path, deep: float | None = None):
    """A part as it was modelled, with the paint of its drawings."""
    return _part(folder, None, deep)


def beside(vertices, faces, fist: float) -> tuple[float, float] | None:
    """How far aside, in x and z, the shaft of a thing is from a hand that closes at the origin. (0, 0) when the hand has hold of
    it, None when nothing of the thing is at that height.

    The hand closes at the middle of the outline, and that is where the shaft is only while the two sides of a thing are alike. A
    flag tied to a pike or a lamp that came out deeper than it was drawn moves the middle away from the shaft, and the hand closed
    on air beside it. What runs through most of the length is a shaft; a second handle or a tassel at that height is not. A thing
    may have several, as shears have two grips, and it is enough that the hand has hold of one."""
    from scipy.ndimage import binary_dilation, label

    cell = fist / 4
    slices, low = holding.sections(vertices, faces, cell)
    marks, count = label(slices[max(0, -4 - low[1]):max(0, 4 - low[1])].any(axis=0), np.ones((3, 3)))
    if not count:
        return None
    pieces = [(slices[:, binary_dilation(marks == k)].any(axis=1).mean(), (np.argwhere(marks == k) + (low[0], low[2]) + 0.5) * cell) for k in range(1, count + 1)]
    longest = max(run for run, _ in pieces)
    gap, near = min(((float(np.linalg.norm(places, axis=1).min()), places) for run, places in pieces if run >= SHAFT * longest), key=lambda piece: piece[0])
    return (0.0, 0.0) if gap <= HELD * fist else tuple(float(v) for v in near.mean(axis=0))


SHAFT = 0.6  # what runs as far through a thing as this share of its longest piece is a shaft too
HELD = 0.5  # how much of a fist's reach may be between its middle and what it holds


def fit_handle(vertices, faces, fist):
    """Measure the shaft on both sides of the palm, then taper a broad grip without moving its ends."""
    sections = []
    triangles = vertices[faces]
    for height in (-fist, 0.0, fist):
        crossed = triangles[(triangles[:, :, 1].min(axis=1) <= height) & (triangles[:, :, 1].max(axis=1) > height)]
        if not len(crossed):
            raise ValueError("fit_grip needs an uninterrupted shaft through the palm. Move grip away from the end")
        a, b = crossed.reshape(-1, 3), np.roll(crossed, 1, axis=1).reshape(-1, 3)
        hit = (a[:, 1] <= height) != (b[:, 1] <= height)
        a, b = a[hit], b[hit]
        points = a + (b - a) * ((height - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
        sections.append(points[:, [0, 2]])
    centre = np.median([(p.min(axis=0) + p.max(axis=0)) / 2 for p in sections], axis=0)
    radius = max(np.linalg.norm(p - centre, axis=1).max() for p in sections)
    facts = {"radius_before_m": round(float(radius), 5), "fist_radius_m": round(fist, 5)}
    if radius <= fist and np.linalg.norm(centre) <= fist / 2:
        return vertices, {**facts, "changed": False}
    if radius < 1e-6 or np.linalg.norm(centre) > 2 * fist:
        raise ValueError("ambiguous grip section. Check the shaft direction and grip height")
    y = vertices[:, 1]
    span = np.where(y < 0, -y.min(), y.max())
    if span.min() <= fist:
        raise ValueError("leave space on both sides of the grip")
    blend = 1 - np.clip((abs(y) - fist) / np.minimum(3 * fist, span - fist), 0, 1)
    blend = (blend * blend * (3 - 2 * blend))[:, None]
    scale = min(1.0, .72 * fist / radius)
    result = vertices.copy()
    xz = vertices[:, [0, 2]]
    result[:, [0, 2]] = xz + blend * ((xz - centre) * scale - xz)
    if not np.any(blend >= .99):
        raise ValueError("handle has too few mesh sections. Subdivide the shaft before fitting")
    return result, {**facts, "changed": True, "scale": round(float(scale), 5)}


def painted_prop(folder: Path, length: float, grip: float, roll: float, tone=None, deep: float | None = None, fist: float | None = None, *, fit=False):
    """A painted prop with its grip at the origin and its length along +Y. `fist` is the reach of the hand that will close there."""
    vertices, faces, coat = _part(folder, tone, deep)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    v = (vertices - (low + high) / 2) * (length / (high[1] - low[1]))
    v[:, 1] += length * (0.5 - grip)
    if fist:
        aside = beside(v, faces, fist)
        if aside is None:
            coat = replace(coat, report={**coat.report, "held": "nothing"})
        elif any(aside):
            v -= (aside[0], 0.0, aside[1])
            coat = replace(coat, report={**coat.report, "moved_into_hand_m": round(float(np.hypot(*aside)), 3)})
        if fit:
            v, fit_report = fit_handle(v, faces, fist)
            coat = replace(coat, report={**coat.report, "grip_fit": fit_report})
    return v @ combat._r(np.radians(roll), 1).T, coat


def _bow(folder: Path, tone=None):
    """A bow drawn from the side with its tips to the right, fitted to the kit's string and arrow."""
    vertices, _, coat = _part(folder, tone)
    y, z = folk.BOW_TIP
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    size = 2.06 * y / (high[1] - low[1])
    tall = (vertices[:, 1] - (low[1] + high[1]) / 2) * size
    # The belly rests in the fist and both tips meet the ends of the string.
    ends = np.abs(tall) > 0.95 * y
    grip = np.abs(tall) < 0.1 * y
    back, belly = np.median(vertices[ends, 0]), np.median(vertices[grip, 0])
    deep = (vertices[:, 0] - belly) * z / (back - belly)
    # A bow lies in one plane. The geometry of a side view often curves its limbs sideways, past the string and the fist.
    flat = vertices[:, 2] * size
    flat -= np.polyval(np.polyfit(tall, flat, 2), tall)
    v = np.column_stack([flat, tall, deep])
    if np.linalg.det(np.array([[0, 0, size], [0, size, 0], [z / (back - belly), 0, 0]])) < 0:
        coat = replace(coat, faces=coat.faces[:, ::-1])
    return v, coat


def _wrists(scene, held):
    """Keep fists within what a wrist can do. What an attack asks for beyond that, the weapon turns inside the fist,
    so its aim stays exact. Rigid kit hands need no such limit, but skin over a wrist tears."""
    fixed = {slot: combat.matrix(scene.doc["nodes"][scene.ids[slot]].get("rotation", (0, 0, 0, 1))) for slot in held.values() if slot}

    def settle(pose):
        for side, slot in held.items():
            key = "hand_" + side, "rotation"
            if key not in pose:
                continue
            asked = combat.matrix(pose[key])
            turned = asked @ GRIP.T
            x, y, z, w = combat.quaternion(turned)
            twist = 2 * np.arctan2(y, w)
            bent = turned @ combat._r(twist, 1).T
            angle = float(np.arccos(np.clip((np.trace(bent) - 1) / 2, -1, 1)))
            # Sines stay smooth when a turn passes through half a circle and changes its sign.
            if angle > 1e-6:
                bent = combat.matrix(combat.slerp(np.array([0, 0, 0, 1.0]), combat.quaternion(bent), BEND * np.sin(angle) / angle))
            fist = bent @ combat._r(TWIST * np.sin(twist), 1) @ GRIP
            pose[key] = combat.quaternion(fist)
            if slot:
                pose[slot, "rotation"] = combat.quaternion(fist.T @ asked @ fixed[slot])
        return pose

    return settle


def clearance(arm, shield, near):
    """How far a shield has to stand off so that it just touches the arm behind it; None when the arm is not behind it.
    Every point of the arm is held against the inner side of the shield over that very point. The deepest point of the
    one and the shallowest of the other lie far apart on a curved shield, and it hung a hand's breadth beside its carrier."""
    from scipy.spatial import cKDTree

    over = cKDTree(shield[:, :2]).query_ball_point(arm[:, :2], near)
    needs = [depth - shield[found, 2].min() for depth, found in zip(arm[:, 2], over) if found]
    return float(max(needs)) if needs else None


def _prop(joints: Joints, piece: Piece, folder, program, pitch=None):
    """One painted prop with its grip at the origin, ready to be mounted."""
    slot, spec = piece.id, piece.sculpt
    if slot == "bow":
        return _bow(folder, program.tone)
    # A hand with fingers looks for the shaft and the edge itself, and what the program wants beyond that comes on top.
    roll = 0.0 if program.hands and slot != "shield" else spec.roll
    fist = None if slot == "shield" else FIST * joints.height
    if piece.fit_grip and pitch is not None:
        fist = min(fist, holding.MAX_GRIP_RADIUS * pitch)
    return painted_prop(folder, spec.size, spec.grip, roll, program.tone, depth(spec), fist, fit=piece.fit_grip)


def _equip(scene, joints: Joints, slot, spec, prop, forearm, program, seat=None, inner=None):
    """Mount one painted prop. `forearm` holds the skin of the left forearm and fist in that joint's frame. `seat` is the place in the
    hand for a hand with fingers, and `inner` the side of a shield that touches such a hand. Without them a thing sits in a closed fist
    straight on from the forearm."""
    v, coat = prop
    reach = PALM * joints.height
    parent = PROPS[slot]
    if slot == "shield":
        fore = np.linalg.norm(np.subtract(joints.wrist, joints.shoulder)) / 2
        at = np.array([0.075 * joints.height * 0.6, -0.8 * fore, 0.0])
        # Push the shield out along its own face until its inner side clears the arm and the fist behind it.
        tilt = combat._r(MOUNT, 0)
        behind = (forearm - at) @ tilt
        gap = clearance(behind, v if inner is None else inner, 0.012 * joints.height)
        if gap is None:
            gap = 0.05 * joints.height
        scene.node(slot, slot, parent, tuple(float(x) for x in at + tilt[:, 2] * gap))
        biped._turn(scene, slot, MOUNT, 0)
    else:
        # Undo the grip angle used when the hand was bound: the fist hangs along the forearm.
        out = GRIP.T @ (0, -reach, 0)
        scene.node(slot, slot, parent, tuple(float(x) for x in (out if seat is None else seat)))
    if slot == "bow":
        biped._size(scene, "bow", spec.size / (2 * folk.BOW_TIP[0]))
    paint_mesh(scene, slot, v, coat, glow=program.glow)
    return {"slot": slot, "length_m": spec.size, "triangles": len(coat.faces), **coat.report}


def sized(piece: Piece, folder: Path) -> Piece:
    """A part with its real size. Where it has a base, the program gives the size of that, so what was drawn taller or
    lower than the base is taller or lower: a ruin keeps the scale of the building it was."""
    if not (piece.base and piece.sculpt):
        return piece
    with Image.open(folder / "front.png") as own, Image.open(folder / "base" / "front.png") as base:
        size = piece.sculpt.size * own.height / base.height
    return piece.model_copy(update={"sculpt": piece.sculpt.model_copy(update={"size": size})})


def skinned(scene, bones, bind, vertices, coat, order, weights, glow=None):
    """Hang the painted body on its joints. `bind` holds the place and the axes every joint has in the pose the body was sculpted in."""
    inverse = []
    for name in bones:
        world = np.eye(4)
        world[:3, 3], world[:3, :3] = bind[name]
        inverse.append(np.linalg.inv(world).T.ravel())
    scene.node("figure", "body", "body")
    index = scene.ids["figure"]
    # Skinned geometry follows its joints only.
    scene.doc["nodes"][0]["children"].remove(index)
    scene.doc["scenes"][0]["nodes"].append(index)
    scene.doc["skins"] = [{"name": "figure", "joints": [scene.ids[b] for b in bones], "skeleton": 0, "inverseBindMatrices": scene.store(inverse, "MAT4")}]
    scene.doc["nodes"][index]["skin"] = 0
    paint_mesh(scene, "figure", vertices, coat, {
        "JOINTS_0": scene.store(order[coat.source], "VEC4", 34962, 5123), "WEIGHTS_0": scene.store(weights[coat.source], "VEC4", 34962),
    }, glow=glow)


def draped(scene, spec, joints: Joints, bind, vertices, coat, order, weights, owner, free):
    """Hang the long clothes of a body on joints of their own. Returns what `skinned` needs, and what makes them swing."""
    glued = drape.bridges(vertices, coat.source[coat.faces], owner, free, joints.height)
    coat, vertices, source = drape.closed(coat, vertices, glued)
    order, weights, owner = order[source], weights[source], owner[source]
    held = (owner > 0).astype(float)
    found = drape.find(vertices, joints, held, resolve_settings().get("drape"), spec.waist, spec.hem, spec.strips)
    every = np.zeros((len(vertices), len(BONES)))
    np.add.at(every, (np.arange(len(vertices))[:, None], order), weights)
    legs = every[:, [BONES.index(name) for name in drape.CARRY]]
    legs[:, 0] += 1 - legs.sum(axis=1)
    found = drape.carried(found, vertices[held < 0.5], legs[held < 0.5])
    mine = drape.sides(found, joints, vertices, coat.source[coat.faces], drape.cloth(found, joints, vertices, held), held)
    coat, vertices, source, cloth = drape.cut(coat, vertices, mine)
    bones = (*BONES, *drape.hang(scene, found, bind))
    order, weights = order[source].astype(np.int64), weights[source].copy()
    on, values, body = drape.weights(found, vertices[cloth], len(BONES))
    whole = np.zeros((int(cloth.sum()), len(bones)))
    for joints_of, part in ((order[cloth], weights[cloth] * body[:, None]), (on, values)):
        np.add.at(whole, (np.arange(len(whole))[:, None], joints_of), part)
    order[cloth], weights[cloth] = dense_to_sparse(whole, 4)
    report = {"waist": round(found.waist / joints.height, 3), "hem": [round(float(x) / joints.height, 3) for x in (found.hem.min(), found.hem.max())],
              "joints": len(bones) - len(BONES), "share_of_points": round(float(cloth.mean()), 3), "leg_radius": [round(x / joints.height, 3) for x in found.legs],
              "arms_free_up_to": [round(x / joints.height, 3) for x in free], "triangles_cut_from_arms": int(glued.sum())}
    return bones, vertices, coat, order.astype(np.uint16), weights, found, report


def checked(program: Program) -> dict[str, Piece]:
    """The parts of a figure whose body is sculpted, or the reason why they cannot become one."""
    if program.stands:
        from .bodies import checked as carried

        return carried(program)
    parts = biped.checked(program)
    if not parts["body"].sculpt:
        raise ValueError("sculpt the body, or leave out --art to use the kit's own shapes")
    if plain := [name for name, piece in parts.items() if name in PROPS and not piece.sculpt]:
        raise ValueError(f"kit shapes do not match a sculpted body; add a sculpt line for {', '.join(plain)}")
    return parts


def preview(program: Program, art: Path):
    """Compile an armour kit program whose body and equipment were sculpted into `art`. Returns GLB bytes and a report.

    A body that stands on four legs has no hands for the kit's equipment, so `bodies` measures and moves it."""
    if program.stands:
        from .bodies import preview as carried

        return carried(program, art)
    parts = {name: sized(piece, art / name) for name, piece in checked(program).items()}
    body = parts["body"]
    height = body.sculpt.size
    raw, faces, own = _made(art / "body" / "mesh.glb")
    carries = any(slot in parts for slot in PROPS)
    vertices, joints = measure(raw, faces, height, body.landmarks, held=carries)
    # Hands that hold nothing stay as they were drawn, as open claws, paws or the tips of wings.
    fingers = program.hands if carries else None
    coat = _painted(art / "body", vertices, faces, program.tone, own=own)
    if fingers:
        joints, size = holding.wrists(vertices, joints, fingers.wide)
    # Measure the grip and orient the fingers on the same geometry that is mounted below.
    props = {slot: _prop(joints, parts[slot], art / slot, program, size.pitch if fingers else None) for slot in PROPS if slot in parts}
    build = build_for(joints, folk.BUILDS.get(body.shape, folk.PLATE))
    if "bow" in parts:
        build = replace(build, gear=parts["bow"].sculpt.size / (2 * folk.BOW_TIP[0]))
    # The string and arrow of a bow are the only kit shapes left, so only they need finishes. They are as worn as the drawn bow beside them.
    wood = parts["bow"].paint if "bow" in parts else "#6E4A2E"
    scene = Scene(program, {"timber": (wood, 0.0, 0.8), "quiver": ("#8F897C", 0.0, 0.8), STEEL: ("#7F878E", 0.3, 0.5), "ivory": ("#B5AB92", 0.0, 0.7)})
    bind = _skeleton(scene, joints, build, holding.GRIP if fingers else GRIP)

    def solve(points, triangles):
        if body.drape or body.free_arms:
            # Weights must not run from a hand into the robe it touches.
            owner, free = drape.limbs(points, triangles, joints)
            return _weights(points, triangles[~drape.bridges(points, triangles, owner, free, height)], joints, bind, owner=owner, free=free)
        return _weights(points, triangles, joints, bind)

    order, weights, binding = bound(solve, vertices, faces, own)
    if body.free_arms:
        owner, free = drape.limbs(vertices, faces, joints)
        if not np.isfinite(free).all():
            raise ValueError("could not trace both arms. Choose a drawing with space between each arm and the torso")
        glued = drape.bridges(vertices, coat.source[coat.faces], owner, free, height)
        if glued.any():
            coat, vertices, source = drape.closed(coat, vertices, glued)
            order, weights = order[source], weights[source]
        binding["free_arms"] = {"bridges_removed": int(glued.sum()), "height_m": free}
    forearm = _forearm(bind, vertices, order, weights)
    bones, follow, cloth, hands = BONES, None, {}, {}
    if body.drape:
        bones, vertices, coat, order, weights, hung, cloth = draped(scene, body.drape, joints, bind, vertices, coat, order, weights, *drape.limbs(vertices, faces, joints))
        again = {s.phase for s in program.sheets if s.loop} | {p.id for p in program.phases if p.action == "idle" or p.action in combat.STRIDES}
        follow = lambda poses, intervals, clock: drape.swing(scene, hung, joints, bind, poses, intervals, clock, again)  # noqa: E731
    seats, inner, settle = {}, None, None
    if fingers:
        grips, kinds = holding.taken(program, {slot: (v * build.gear if slot == "bow" else v, prop.source[prop.faces]) for slot, (v, prop) in props.items()}, size.pitch)
        bones, vertices, coat, order, weights, hands = holding.fitted(scene, size, bind, (bones, vertices, coat, order, weights), kinds)
        forearm = _forearm(bind, vertices, order, weights)
        trunk = {name: vertices[(weights * (order == BONES.index(name))).sum(axis=1) > 0.5] - bind[name][0] for name in ("body", "chest", "head")}
        seats, follow = _held(scene, program, build, size.pitch, props, grips, kinds, parts, trunk, hands, follow)
        if "shield" in props:
            v, prop = props["shield"]
            inner = holding.inside(v, prop.source[prop.faces], size.pitch)
        settle = lambda pose: pose  # noqa: E731
    skinned(scene, bones, bind, vertices, coat, order, weights, program.glow)
    equipment = [_equip(scene, joints, slot, parts[slot].sculpt, prop, forearm, program, seats.get(slot), inner if slot == "shield" else None) for slot, prop in props.items()]
    if "bow" in parts:
        _bowstring(scene)
    held = {"right": "weapon" if "weapon" in parts else None, "left": next((s for s in ("bow", "offhand") if s in parts), None)}
    intervals = biped._motion(scene, program, build, settle or _wrists(scene, held), follow)
    data = scene.pack()
    return data, {
        "revision": program.revision, "source_sha256": hashlib.sha256(data).hexdigest(), "status": "unreviewed preview",
        "kit": "embody-v1", "parts": dict(scene.bindings), "intervals": intervals, "clip": program.asset if intervals else None,
        "triangles": len(coat.faces if fingers or body.free_arms else faces) + sum(e["triangles"] for e in equipment),
        "joints": {k: v if isinstance(v, float) else list(v) for k, v in joints.__dict__.items()},
        "paint": coat.report, "binding": binding, "equipment": equipment, **({"drape": cloth} if cloth else {}), **({"hands": hands} if hands else {}),
    }


def _forearm(bind, vertices, order, weights):
    """The skin of the left forearm and its fist, in that joint's frame."""
    elbow, turn = bind["forearm_left"]
    arm = np.isin(order, [BONES.index("forearm_left"), BONES.index("hand_left")])
    return (vertices[(weights * arm).sum(axis=1) > 0.5] - elbow) @ turn


def _held(scene, program, build, pitch, props, grips, kinds, parts, trunk, report, after):
    """Lay what a figure carries into hands with fingers. Changes `props`. Returns their places in the hands and what closes the hands
    in every pose, before `after` moves the clothes."""
    seats, slots = {}, {"right": "weapon" if "weapon" in props else None, "left": next((slot for slot in ("bow", "offhand", "shield") if slot in props), None)}
    offsets = {side: holding.within(kind, radius, pitch, side) for side in slots for kind, radius in list(kinds[side].items())[-1:]}
    # Keep the actual palm centres for the clip audit, before the bow is offset to its arrow.
    report["centres_m"] = {side: offset.tolist() for side, offset in offsets.items()}
    shelf = 0.0
    for side, slot in slots.items():
        if slot not in grips:
            continue
        v, coat = props[slot]
        if slot == "bow":
            offsets[side] = seats[slot] = offsets[side] - grips[slot].at
            shelf = float(np.quantile(v[np.abs(v[:, 1]) < 0.03, 0], 0.98)) + 0.008
        else:
            seats[slot] = offsets[side]
            props[slot] = holding.laid(v, grips[slot]), coat
    report["things"] = {slot: {"radius_m": round(grip.radius, 4), "moved_m": round(float(np.linalg.norm(grip.at)), 3)} for slot, grip in grips.items()}
    guard = None
    if slots["left"] == "shield":
        v, coat = props["shield"]
        guard = holding.spread(v, coat.source[coat.faces], 1.5 * pitch)
    blades = {side: slot for side, slot in slots.items() if slot in ("weapon", "offhand")}
    firm = {side: holding.drawn(grips[slot]) for side, slot in blades.items()} if program.hands.firm else None
    limits = dict(resolve_settings().get("hold"))
    ease = tuple(limits.pop("ease"))
    task = holding.Task(slots, offsets, build.palm, pitch, {side: grips[slot].single for side, slot in blades.items()}, grips["weapon"].ends if "weapon" in grips else (0.0, 0.0), shelf * build.gear, build.gear, trunk, firm, guard,
                        ease if program.hands.easy else None)

    def follow(poses, intervals, clock):
        blows = [(i["start_s"], i["contact_s"], i["end_s"]) for i in intervals if "strike" in i]
        poses = holding.solve(scene, task, holding.Limits(**limits), poses, np.array(clock), blows, report, [i["start_s"] for i in intervals])
        return after(poses, intervals, clock) if after else poses

    return seats, follow


def _bowstring(scene):
    """The kit's own string and arrow, which the shooting action bends and looses."""
    y, z = folk.BOW_TIP
    for name, end in (("string_upper", y), ("string_lower", -y)):
        scene.node(name, "bow", "bow", (0, end, z)).bar("ivory", (0, 0, 0), (0, 1, 0), 0.006, sides=5)
    folk.arrow(scene.node("arrow", "bow", "bow", (0, 0, y)))
    scene.meshes()
