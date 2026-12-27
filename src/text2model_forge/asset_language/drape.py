"""Give the long clothes of a generated body joints of their own.

A generated body and what it wears are one surface. The robe is a thin shell around whole legs with air between them, and it is
grown together with them where they touch. Bound to the legs alone it bends at the knee like a trouser leg. A `drape` line cuts
the shell off the legs, hangs it from the waist on a ring of joint chains and lets it swing: it keeps the shape it was drawn in,
follows the body late, is pushed out by the legs and stops at the ground. That is worked out once and recorded as joint turns,
so whatever plays the clip needs no cloth of its own. Lengths in metres, +Y up, +Z front.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..articulation.capsules import segment_distance
from ..articulation.physics import push_out

SIDES = (("right", -1), ("left", 1))
COLUMNS, ROWS = 24, 12  # points of the cloth: around the waist, and from it down to the hem
AROUND = 12  # chains of joints around the waist
GRAVITY = 9.81
CARRY = ("body", *(f"{part}_{side}" for side, _ in SIDES for part in ("thigh", "shin", "foot")))


@dataclass(frozen=True)
class Drape:
    """Where the cloth of one body lies in the pose it was sculpted in."""

    waist: float
    middle: float  # its axis, forward of the body's
    hem: np.ndarray  # height at each column
    rest: np.ndarray  # columns x (rows + 1) x 3
    legs: tuple[float, float]  # radius of a thigh and of a shin
    links: int
    rules: dict  # `drape` of the settings
    strips: bool = False  # nothing but what hangs between the legs
    on: np.ndarray | None = None  # columns x (rows + 1) x `CARRY`: how the body and the legs would carry the cloth if it lay on them

    def names(self):
        return [[f"drape_{column}_{link}" for link in range(self.links)] for column in range(AROUND)]


def _around(points, middle):
    """Angle from the front, counted towards the left, and distance from the axis of the cloth."""
    x, z = points[:, 0], points[:, 2] - middle
    return np.arctan2(x, z) % (2 * np.pi), np.hypot(x, z)


def _sampled(table, angle, row):
    """Read a table of columns (which close into a ring) and rows between its entries."""
    column = angle / (2 * np.pi) * len(table)
    a, u = np.floor(column).astype(int) % len(table), column % 1
    row = np.clip(row, 0, table.shape[1] - 1)
    b = np.minimum(row.astype(int), table.shape[1] - 2)
    v = row - b
    c = (a + 1) % len(table)
    return (table[a, b] * (1 - v) + table[a, b + 1] * v) * (1 - u) + (table[c, b] * (1 - v) + table[c, b + 1] * v) * u


def _filled(table):
    """Close the gaps of a table of columns with what lies beside them around the ring."""
    out = np.array(table, float)
    for row in out.T:
        known = np.flatnonzero(np.isfinite(row))
        if len(known):
            row[:] = np.interp(np.arange(len(row)), np.r_[known - len(row), known, known + len(row)], np.tile(row[known], 3))
    return out


def _axis(points, joints, s):
    """The leg of side `s` at the height of every point, in the pose the body was sculpted in: (x, z)."""
    t = np.clip((joints.hip - points[:, 1]) / (joints.hip - joints.ankle[1]), 0, 1)
    return s * (joints.hips + t * (joints.ankle[0] - joints.hips)), t * joints.ankle[2]


def _off_leg(points, joints):
    return np.min([np.hypot(points[:, 0] - x, points[:, 2] - z) for x, z in (_axis(points, joints, s) for _, s in SIDES)], axis=0)


def limbs(vertices, faces, joints):
    """Which points are an arm in the pose the body was sculpted in: 0 for none, 1 for the right one and 2 for the left, and how high up
    each arm hangs down from its armpit. A hand that touches the robe is one surface with it, and so is a wide sleeve with the side of
    the body. On some levels the arm lies clear of the body, and from there it goes on as wide as it is there."""
    from scipy.ndimage import label

    from ..articulation.volume_weights import voxelize

    height, grid = joints.height, voxelize(vertices, faces, 176, close=1)
    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    top, end = np.array(joints.shoulder), np.array(joints.wrist)
    way = (end - top) / (end[1] - top[1])
    xs, ys, zs = (origin[k] + (np.arange(solid.shape[k]) + 0.5) * size for k in range(3))
    owner, clear, free, seen = np.zeros(solid.shape, np.uint8), np.zeros(solid.shape, bool), [], []
    for mark, (_, s) in enumerate(SIDES, 1):
        alone = {}
        for j in np.flatnonzero((ys < top[1]) & (ys > end[1] - 0.12 * height)):
            pieces, count = label(solid[:, j, :])
            x, _, z = top + way * (ys[j] - top[1])
            best = None
            for piece in range(1, count + 1):
                i, k = np.nonzero(pieces == piece)
                off = np.hypot(xs[i].mean() - s * x, zs[k].mean() - z)
                # What reaches to the middle is the body, with or without the arm.
                if len(i) > 5 and (s * xs[i]).min() > 0.35 * x and off < 0.09 * height and (best is None or off < best[0]):
                    best = off, piece, xs[i].mean(), zs[k].mean(), np.hypot(xs[i] - xs[i].mean(), zs[k] - zs[k].mean()).max(), z - zs[k].min()
            if best:
                alone[j] = best[2:], pieces == best[1]
        # A tuft of fur or the point of a pauldron is not an arm. What is far wider than one, and that behind it, has the edge of a cloak with it.
        usual = np.median([at[2] for at, _ in alone.values()]) if alone else 0
        alone = {j: (at[:3], piece) for j, (at, piece) in alone.items() if at[2] > 0.5 * usual and min(at[2:]) < 2.5 * usual}
        for j, (_, piece) in alone.items():
            owner[:, j][piece], clear[:, j][piece] = mark, True
        seen.append({j: at for j, (at, _) in alone.items()})
    for mark, (_, s) in enumerate(SIDES, 1):
        alone, other = seen[mark - 1], seen[2 - mark]
        if not alone:
            free.append(-np.inf)
            continue
        # Where only the other arm lies clear, this one is as wide and as far forward as that.
        at_level = {**{j: (-x, z, reach) for j, (x, z, reach) in other.items() if j > min(alone)}, **alone}
        known = np.array(sorted(at_level))
        wide = float(np.median([at_level[k][2] for k in known[-6:]]))
        free.append(float(max(ys[known[-1]], top[1] - 1.4 * wide)))
        # The arm goes on to its joint in the shoulder.
        levels, line = [*known, (top[1] - origin[1]) / size], [*(at_level[k] for k in known), (s * top[0], top[2], wide)]
        middle = line[0][1]
        for j in range(max(known[0] - round(0.03 * height / size), 0), int((free[-1] - origin[1]) / size) + 1):
            x, z, reach = (np.interp(j, levels, [at[m] for at in line]) for m in range(3))
            # Outside of its axis there is nothing but the arm and its sleeve, however wide they are.
            out, deep = s * (x - xs)[:, None], np.abs(zs - z)
            # An elbow bends behind the line: the arm is followed to where it is. What is deeper than an arm has the cloak behind it.
            parts, _ = label((out < 0) & solid[:, j])
            at = [zs[np.nonzero(parts == part)[1]] for part in np.unique(parts[:, np.abs(zs - middle) < reach]) if part]
            if j not in at_level and at and np.ptp(at := min(at, key=lambda k: abs(k.mean() - middle))) < 2.2 * reach:
                z = at.mean()
            middle, deep = z, np.minimum(deep, np.abs(zs - z))[None]
            near = np.where(out > 0, (np.hypot(out, deep) < reach) & (j not in alone), deep < 1.5 * reach)
            owner[:, j][near & solid[:, j]] = mark
    cells = np.clip(np.floor((vertices - origin) / size).astype(int), 0, np.array(solid.shape) - 1)
    owner, clear = owner[tuple(cells.T)], clear[tuple(cells.T)]
    # A small spot of the body that nothing joins to the arm but the room between them is not the arm: the edge of a cloak behind it.
    of = owner[faces]
    whole = of.min(axis=1) == of.max(axis=1)
    piece, bounds = _pieces(faces[whole], len(vertices)), np.unique(faces[~whole])
    many = np.bincount(piece)
    arm, on = clear & (owner > 0), np.isin(piece, piece[bounds])
    for mark in np.unique(owner[owner > 0]):
        arm |= (owner == mark) & (many[piece] > many[piece[owner == mark]].max() / 4)
    owner[on & ~np.isin(piece, piece[arm])] = 0
    # What the cut would leave without any hold but the arm is a part of the arm: a thumb, or the tip of a wing.
    glued = bridges(vertices, faces, owner, free, height)
    piece, kept = _pieces(faces[~glued], len(vertices)), faces[~glued]
    size, arm = np.bincount(piece[kept[:, 0]], minlength=len(vertices)), np.zeros(len(vertices), bool)
    arm[piece[owner > 0]] = True
    loose = (size > 0) & ~arm & (np.arange(len(vertices)) != size.argmax())
    for mark in (1, 2):
        beside = faces[glued & (owner[faces].max(axis=1) == mark)]
        held = np.unique(piece[beside])
        owner[np.isin(piece, held[loose[held]])] = mark
    return owner, free


def bridges(vertices, faces, owner, free, height):
    """Triangles that grow from an arm to what it touches. Where the arm meets the shoulder it belongs together."""
    of = owner[faces]
    mixed = of.min(axis=1) != of.max(axis=1)
    top = vertices[faces][..., 1].max(axis=1)
    return mixed & (top < np.array([np.inf, *free])[of.max(axis=1)] - 0.01 * height)


def _pieces(joined, count):
    """The number of the piece that each of `count` points is in, where every row of `joined` holds points that belong together."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ends = np.concatenate([joined[:, k : k + 2] for k in range(joined.shape[1] - 1)])
    return connected_components(coo_matrix((np.ones(len(ends)), ends.T), shape=(count, count)), directed=False)[1]


def closed(coat, vertices, glued):
    """The painted surface without the triangles in `glued`, with a lid on every hole that this leaves. Returns the coat, the points
    and which point each one was made from."""
    of = coat.source[coat.faces]
    count = len(vertices)
    # A crumb between the two would float in the air.
    label = _pieces(of[~glued], count)
    size = np.bincount(label[of[~glued][:, 0]], minlength=label.max() + 1)
    touched = np.zeros(count, bool)
    touched[np.unique(of[glued])] = True
    crumb = np.isin(label, np.intersect1d(np.flatnonzero(size < 60), np.unique(label[touched])))
    gone = glued | crumb[of].all(axis=1)
    edges = lambda triangles: np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])  # noqa: E731
    key = lambda e: e.min(axis=1) * count + e.max(axis=1)  # noqa: E731
    kept, corners = edges(of[~gone]), edges(coat.faces[~gone])
    open_ = np.isin(key(kept), key(edges(of[gone])))
    # Where two triangles still meet, the surface is whole.
    _, inverse, times = np.unique(key(kept), return_inverse=True, return_counts=True)
    open_ &= times[inverse] == 1
    rim, corner = kept[open_], corners[open_]
    faces, points, source, uv, made = [coat.faces[~gone]], [vertices], [coat.source], [coat.uv], [np.arange(count)]
    if len(rim):
        ring = _pieces(rim, count)[rim[:, 0]]
        for k, which in enumerate(np.unique(ring)):
            mine = ring == which
            middle = vertices[rim[mine]].reshape(-1, 3).mean(axis=0)
            nearest = np.linalg.norm(vertices[rim[mine][:, 0]] - middle, axis=1).argmin()
            points.append(middle[None])
            made.append(rim[mine][nearest, :1])
            source.append([count + k])
            uv.append(coat.uv[corner[mine][nearest, :1]])
            faces.append(np.column_stack([corner[mine][:, 1], corner[mine][:, 0], np.full(mine.sum(), len(coat.source) + k)]))
    return replace(coat, faces=np.concatenate(faces), source=np.concatenate(source).astype(coat.source.dtype), uv=np.concatenate(uv)), np.concatenate(points), np.concatenate(made)


def find(vertices, joints, arms, rules, waist: float | None = None, hem: float | None = None, strips: bool = False) -> Drape:
    """Measure the cloth between the waist and the hem. `arms` tells how much of every point belongs to an arm."""
    height = joints.height
    top = waist * height if waist else joints.hip + 0.05 * height
    here = (vertices[:, 1] < top) & (vertices[:, 1] > 0.09 * height) & (arms < 0.5)
    v = vertices[here]
    # Between the legs there is nothing but cloth, in front and behind. How far down it goes there is the length of the garment.
    between = v[(np.abs(v[:, 0]) < 0.35 * (joints.hips + joints.ankle[0]) / 2) & (v[:, 1] < joints.hip - 0.06 * height)]
    if hem is None and len(between) < 60:
        raise ValueError("no cloth between the legs; a drape needs a skirt, a robe or a coat that hangs below the hips")
    end = hem * height if hem else float(np.quantile(between[:, 1], 0.03))
    if top - end < 0.08 * height:
        raise ValueError(f"the cloth ends {(top - end) / height:.2f} of the height below the waist, which is too short to hang")
    middle = float((np.quantile(between[:, 2], 0.03) + np.quantile(between[:, 2], 0.97)) / 2) if len(between) else 0.0
    below = v[(v[:, 1] < end - 0.02 * height)]
    shin = float(np.quantile(_off_leg(below, joints), 0.8)) if len(below) > 60 else 0.04 * height
    shin = float(np.clip(shin, 0.028 * height, 0.06 * height))
    # The inner side of a thigh is bare in the model, where the cloth touches the outer one.
    thighs = v[(v[:, 1] < joints.hip - 0.04 * height) & (v[:, 1] > max(end, 0.25 * height))]
    x, z = np.abs(thighs[:, 0]), thighs[:, 2]
    at, deep = _axis(thighs, joints, 1)
    inner = (at - x)[(x < at) & (np.abs(z - deep) < 0.02 * height) & (x > 0.01 * height)]
    thigh = float(np.clip(np.median(inner) if len(inner) > 30 else 1.3 * shin, shin, 0.085 * height))
    # A hem in tatters is longer in one place than in another.
    angle, _ = _around(v, middle)
    column = np.round(angle / (2 * np.pi) * COLUMNS).astype(int) % COLUMNS
    cloth = (_off_leg(v, joints) > 1.35 * shin) & (v[:, 1] < joints.hip) & (v[:, 1] > end - 0.05 * height)
    low = np.full(COLUMNS, np.nan)
    for c in range(COLUMNS):
        mine = v[cloth & (column == c), 1]
        if len(mine) > 12:
            low[c] = np.clip(np.quantile(mine, 0.02), end - 0.04 * height, top - 0.08 * height)
    low = _filled(low[:, None])[:, 0] if np.isfinite(low).any() else np.full(COLUMNS, end)
    low = (np.roll(low, 1) + 2 * low + np.roll(low, -1)) / 4
    # The outside of the figure at every column and row is the cloth.
    out = np.full((COLUMNS, ROWS + 1), np.nan)
    down = (top - v[:, 1]) / (top - low[column])
    _, far = _around(v, middle)
    row = np.round(down * ROWS).astype(int)
    for c in range(COLUMNS):
        for r in range(ROWS + 1):
            mine = far[(column == c) & (np.abs(row - r) <= (r == ROWS))] if r < ROWS else far[(column == c) & (np.abs(row - r) <= 1) & (row <= ROWS)]
            if len(mine) > 4:
                out[c, r] = np.quantile(mine, 0.95)
    out = _filled(out)
    for r in range(ROWS + 1):
        if not np.isfinite(out[:, r]).all():
            out[:, r] = out[:, r - 1]
    turn = np.arange(COLUMNS) * 2 * np.pi / COLUMNS
    ys = top - np.arange(ROWS + 1)[None] / ROWS * (top - low[:, None])
    rest = np.stack([np.sin(turn)[:, None] * out, ys, middle + np.cos(turn)[:, None] * out], axis=-1)
    links = int(np.clip(round((top - low.mean()) / (rules["link"] * height)), 2, 4))
    return Drape(float(top), middle, low, rest, (thigh, shin), links, rules, strips)


def share(drape: Drape, points):
    """Where points lie on the cloth: angle, how far down from the waist (0) to the hem (1), and how far inside the outer side."""
    angle, far = _around(points, drape.middle)
    low = _sampled(np.repeat(drape.hem[:, None], 2, axis=1), angle, np.zeros(len(points)))
    down = (drape.waist - points[:, 1]) / (drape.waist - low)
    outside = _sampled(np.linalg.norm(drape.rest[..., [0, 2]] - (0, drape.middle), axis=-1), angle, down * ROWS)
    return angle, down, outside - far


def cloth(drape: Drape, joints, points, arms):
    """Which points belong to the cloth and not to a leg, an arm or a foot."""
    height, thick = joints.height, drape.rules["thick"] * joints.height
    _, down, inside = share(drape, points)
    if drape.strips:
        # The skin of a bare leg is as far out as the strip beside it. Taken for cloth, it would leave an open knee behind.
        along = np.clip((joints.hip - points[:, 1]) / (joints.hip - joints.ankle[1]), 0, 1)
        leg = drape.legs[0] + along * (drape.legs[1] - drape.legs[0])
        between = (np.abs(points[:, 0]) < 0.8 * _axis(points, joints, 1)[0]) & (_off_leg(points, joints) > 1.15 * leg)
        return (down > 0) & (arms < 0.5) & between & (inside < 3 * thick) & (points[:, 1] > 0.1 * height)
    outer = (down < 1.02) & (inside < thick)
    # What hangs clear of both legs is cloth wherever it lies, a fold or a strip below the hem.
    thigh, shin = drape.legs
    clear = (_off_leg(points, joints) > 1.35 * max(thigh, shin)) & (points[:, 1] > 0.1 * height) & (inside < 3 * thick)
    return (down > 0) & (arms < 0.5) & (outer | clear)


def carried(drape: Drape, points, shares):
    """The cloth together with how the body carries it where it lies: `shares` has for every point of the surface a column for each joint
    of `CARRY`."""
    from scipy.spatial import cKDTree

    _, near = cKDTree(points).query(drape.rest.reshape(-1, 3), k=16)
    on = shares[near].mean(axis=1).reshape(*drape.rest.shape[:2], len(CARRY))
    return replace(drape, on=on / np.maximum(on.sum(axis=-1, keepdims=True), 1e-9))


def sides(drape: Drape, joints, points, triangles, taken, arms):
    """Which triangles are cloth: those with most of their corners in `taken`, once each side has given up what it cannot hold. Cloth
    comes down from the waist, so a knee guard that sticks out between the tails of a coat stays on the knee. What the body shows below
    the waist belongs to a foot, a hand or the trunk, so a scrap of the hem goes with the hem. A piece of its own in the drawing stays."""
    mine, whole = taken[triangles].sum(axis=1) >= 2, _pieces(triangles, len(points))[triangles[:, 0]]
    top = share(drape, points)[1][triangles].min(axis=1)
    # A long gown nearly touches the ground, so only what stands on it is a foot.
    body = (top < 0) | (points[triangles, 1].min(axis=1) < 0.04 * joints.height) | (arms[triangles].max(axis=1) > 0.5)
    for cloth in (True, False):
        which = np.flatnonzero(mine == cloth)
        name = _pieces(triangles[which], len(points))[triangles[which, 0]]
        holds = (top[which] < 0.5 if cloth else body[which]) | (np.bincount(name)[name] == np.bincount(whole)[whole[which]])
        mine[which[np.bincount(name, holds)[name] == 0]] = not cloth
    return mine


def cut(coat, vertices, mine):
    """Part the painted surface: the triangles in `mine` go to the cloth. Both sides keep corners of their own along the cut. Returns the
    coat, the points, and which of them are cloth."""
    faces, count = coat.faces.copy(), len(coat.source)
    both = np.intersect1d(np.unique(faces[mine]), np.unique(faces[~mine]))
    moved = np.arange(count)
    moved[both] = count + np.arange(len(both))
    faces[mine] = moved[faces[mine]]
    corner = np.r_[np.arange(count), both]
    hangs = np.zeros(len(corner), bool)
    hangs[np.unique(faces[mine])] = True
    # A point of the surface is needed twice where both sides use it.
    source = coat.source[corner]
    key, inverse = np.unique(np.stack([source, hangs]), axis=1, return_inverse=True)
    parted = replace(coat, source=inverse.ravel(), faces=faces, uv=coat.uv[corner])
    return parted, vertices[key[0]], key[0], key[1].astype(bool)


def weights(drape: Drape, points, first: int):
    """How the points of the cloth follow its joints: (joints, weights, how much is left to the joints they had before). At the waist
    that is everything, so the cloth goes over into the body without a seam."""
    angle, down, _ = share(drape, points)
    column = angle / (2 * np.pi) * AROUND
    a, u = np.floor(column).astype(int) % AROUND, column % 1
    place = np.clip(down, 0, 1) * drape.links
    # Halfway along a link its joint has the point for itself, and towards the next one they share it.
    low = np.floor(place - 0.5).astype(int)
    v = place - 0.5 - low
    ease = np.clip(place / 0.7, 0, 1)
    body = 1 - ease * ease * (3 - 2 * ease)
    upper, lower = np.maximum(low, 0), np.minimum(low + 1, drape.links - 1)
    at = lambda c, link: first + (c % AROUND) * drape.links + link  # noqa: E731
    joints = np.stack([at(a, upper), at(a + 1, upper), at(a, lower), at(a + 1, lower)], axis=1)
    values = np.stack([(1 - v) * (1 - u), (1 - v) * u, v * (1 - u), v * u], axis=1) * (1 - body)[:, None]
    return joints, values, body


def _links(drape, grid):
    """The points of the cloth that carry the joints: moments x around x (links + 1) x 3."""
    soft = (np.roll(grid, 1, axis=1) + 2 * grid + np.roll(grid, -1, axis=1)) / 4
    rows = np.linspace(0, ROWS, drape.links + 1)
    low = np.minimum(rows.astype(int), ROWS - 1)
    part = (rows - low)[:, None]
    chosen = soft[:, :: COLUMNS // AROUND]
    return chosen[:, :, low] * (1 - part) + chosen[:, :, low + 1] * part


def hang(scene, drape: Drape, bind):
    """Add the joints to a scene. They turn with the body, and each stands upright in the pose of the sculpture."""
    at = _links(drape, drape.rest[None])[0]
    names = drape.names()
    for column, chain in enumerate(names):
        parent, origin = "body", bind["body"][0]
        for link, name in enumerate(chain):
            scene.node(name, "body", parent, tuple(float(x) for x in at[column, link] - origin))
            bind[name] = (at[column, link], np.eye(3))
            parent, origin = name, at[column, link]
    return [name for chain in names for name in chain]


# Motion


def _worlds(scene, poses, wanted):
    """Where joints are at every moment of a clip: {name: (turns, places)}."""
    from scipy.spatial.transform import Rotation

    found = {}
    parents = {child: i for i, node in enumerate(scene.doc["nodes"]) for child in node.get("children", ())}
    names = {i: name for name, i in scene.ids.items()}

    def world(name):
        if name not in found:
            node = scene.doc["nodes"][scene.ids[name]]
            rest = {"rotation": node.get("rotation", (0, 0, 0, 1)), "translation": node["translation"]}
            turn, place = (np.array([pose.get((name, prop), rest[prop]) for pose in poses], float) for prop in ("rotation", "translation"))
            turn = Rotation.from_quat(turn).as_matrix()
            if (above := parents.get(scene.ids[name])) is not None:
                over, origin = world(names[above])
                place = origin + np.einsum("nij,nj->ni", over, place)
                turn = over @ turn
            found[name] = turn, place
        return found[name]

    return {name: world(name) for name in wanted}


def _evened(off, part):
    """How far the cloth is from its own shape, evened out a little with the cloth around it."""
    around = (np.roll(off, 1, axis=0) + np.roll(off, -1, axis=0)) / 2
    along = off.copy()
    along[:, 1:-1] = (off[:, :-2] + off[:, 2:]) / 2
    along[:, -1] = 2 * off[:, -2] - off[:, -3]
    return off + part * ((around + along) / 2 - off)


def _capsules(at, drape, joints):
    """The legs at one moment: ends and radius of thighs, shins and feet."""
    thigh, shin = drape.legs
    for side, _ in SIDES:
        foot, sole = at["foot_" + side]
        yield at["thigh_" + side][1], at["shin_" + side][1], thigh
        yield at["shin_" + side][1], sole, shin
        yield sole, sole + foot @ (0, -0.3 * joints.ankle[1], 0.09 * joints.height), 0.9 * shin


def _lying(world, rules):
    """How much the body lies or sits at every moment, from 0 to 1."""
    down = {name: turn[:, :, 1] for name, (turn, _) in world.items()}
    lean = np.degrees(np.arccos(np.clip(down["body"][:, 1], -1, 1)))
    fold = np.max([np.degrees(np.arccos(np.clip((down["body"] * down["thigh_" + side]).sum(axis=1), -1, 1))) for side, _ in SIDES], axis=0)
    t = np.max([np.clip((angle - low) / (high - low), 0, 1) for angle, (low, high) in ((lean, rules["lies"]), (fold, rules["sits"]))], axis=0)
    return t * t * (3 - 2 * t)


def _lain(drape, bind, world):
    """The cloth as it lies on the body and the legs at every moment: moments x columns x (rows + 1) x 3."""
    out = 0
    for k, name in enumerate(CARRY):
        (turn, place), (origin, frame) = world[name], bind[name]
        out = out + drape.on[None, ..., k, None] * (place[:, None, None] + np.einsum("nij,crj->ncri", turn @ np.asarray(frame).T, drape.rest - origin))
    return out


def _joined(played, count, over):
    """One clip of phases that were played for themselves. The first moment of a phase is the last one of the phase before. A phase that
    repeats keeps its round, and the cloth of the other one goes over into it. Between two that repeat it changes at once."""
    out = np.zeros((count, *played[0][1].shape[1:]))
    for (_, before, repeats), (_, after, again) in zip(played, played[1:]):
        if repeats and again:
            continue
        gap, giving = after[0] - before[-1], after if repeats else before
        n = min(over, len(giving) - 1)
        ease = np.linspace(1, 0, n + 1)[:, None, None, None]
        ease = ease * ease * (3 - 2 * ease)
        if repeats:
            after[: n + 1] -= ease * gap
        else:
            before[-n - 1 :] += ease[::-1] * gap
    for chosen, part, _ in played:
        out[chosen] = part
    return out


def swing(scene, drape: Drape, joints, bind, poses, intervals, clock, loops):
    """Add the turns of the cloth to every pose of a clip."""
    from scipy.spatial.transform import Rotation

    world = _worlds(scene, poses, CARRY)
    lying, lain = _lying(world, drape.rules), _lain(drape, bind, world)
    clock = np.asarray(clock)
    rest, height, rules = drape.rest, joints.height, drape.rules
    # In the sculpture some cloth lies on a leg. It may stay as near as it was.
    still = {name: (bind[name][1], np.asarray(bind[name][0], float)) for name in CARRY}
    legs = lambda at: np.array([(a, b) for a, b, _ in _capsules(at, drape, joints)]).swapaxes(0, 1)  # noqa: E731
    wide, air = np.array([radius for *_, radius in _capsules(still, drape, joints)]), rules["air"] * height
    inside = np.maximum(wide + air - segment_distance(rest.reshape(-1, 3), *legs(still)), 0)
    free = np.ones(len(inside), bool)
    down = np.linalg.norm(rest[:, 1:] - rest[:, :-1], axis=-1)
    beside = np.linalg.norm(np.roll(rest, -1, axis=0) - rest, axis=-1)
    origin = np.asarray(bind["body"][0], float)
    length = (drape.waist - drape.hem)[:, None]
    pull = rules["stiff"] ** 2 * GRAVITY / length[..., None]
    played = []

    def settle(p, target, ends):
        """Keep the lengths of the cloth, and the legs and the ground out of it."""
        for _ in range(3):
            gap = np.roll(p, -1, axis=0) - p
            far = np.sqrt(np.einsum("cri,cri->cr", gap, gap))
            over = np.maximum(far - rules["stretch"] * beside, 0) / np.maximum(far, 1e-9) * 0.5
            fix = gap * over[..., None]
            p = p + fix - np.roll(fix, 1, axis=0)
            p = push_out(p.reshape(-1, 3), free, *ends, wide, air, inside).reshape(rest.shape)
            p[..., 1] = np.maximum(p[..., 1], 0.012 * height)
            p[:, 0] = target[:, 0]
            for row in range(1, ROWS + 1):
                step = p[:, row] - p[:, row - 1]
                p[:, row] = p[:, row - 1] + step * (down[:, row - 1] / np.sqrt(np.einsum("ci,ci->c", step, step) + 1e-18))[:, None]
        return p

    for phase in intervals:
        chosen = np.flatnonzero((clock >= phase["start_s"] - 1e-9) & (clock <= phase["end_s"] + 1e-9))
        share_of = (clock[chosen] - phase["start_s"]) / max(phase["end_s"] - phase["start_s"], 1e-9)
        # Cloth does not notice an even walk, only its beginning, which a clip leaves out.
        drift = np.zeros((len(chosen), 3))
        drift[:, 2] = phase["start_z"] + (phase["end_z"] - phase["start_z"]) * share_of
        moment = [{name: (turn[i], place[i] - d) for name, (turn, place) in world.items()} for i, d in zip(chosen, drift)]
        shape = [place + (rest - origin) @ turn.T for turn, place in (m["body"] for m in moment)]
        heavy = [GRAVITY * (m["body"][0][:, 1] - (0, 1, 0)) for m in moment]
        capsules = [legs(m) for m in moment]
        flat = [lain[i] - d for i, d in zip(chosen, drift)]
        low = [lying[i] for i in chosen]
        # The cloth begins as it was drawn, around the legs as they stood there, and the body takes its first pose in it. Hung on a
        # body that bends its knees already, the front of a skirt would begin behind the thighs and stay there.
        early = rules["settle"]
        for states, drawn in ((shape, rest), (heavy, np.zeros(3)), (capsules, legs(still)), (flat, rest), (low, 0.0)):
            states[:0] = [drawn + (states[0] - drawn) * min(1.5 * k / early, 1) for k in range(early)]
        dt = float(clock[chosen[1]] - clock[chosen[0]] if len(chosen) > 1 else 1 / 60) / rules["steps"]
        calm, spread = np.exp(-rules["drag"] * dt), 1 - np.exp(-rules["fold"] * dt)
        p, speed, out = rest.copy(), np.zeros_like(rest), np.zeros((len(shape), *rest.shape))
        order = list(range(early)) + list(range(early, len(shape))) * (rules["loops"] if phase["phase"] in loops else 1)
        for before, now in zip(order, order[1:]):
            if now < before:
                # The round starts again in the moment in which it ended.
                if np.abs(p - out[now]).max() < rules["closed"] * height:
                    break
                out[now] = p
                continue
            for step in range(1, rules["steps"] + 1):
                mix = lambda a, b: a + (b - a) * step / rules["steps"]  # noqa: B023, E731
                target = mix(shape[before], shape[now])
                carried = (shape[now] - shape[before]) / (rules["steps"] * dt)
                speed = speed + dt * (pull * (target - p) + mix(heavy[before], heavy[now]))
                speed = carried + (speed - carried) * calm
                new = settle(target + _evened(p + dt * speed - target, spread), target, mix(capsules[before], capsules[now]))
                new += mix(low[before], low[now]) * (mix(flat[before], flat[now]) - new)
                speed = (new - p) / dt
                p = new
            out[now] = p
        played.append((chosen, out[early:] + drift[:, None, None], phase["phase"] in loops))
    lines = _links(drape, _joined(played, len(poses), rules["over"]))
    start = _links(drape, rest[None])
    turned = _frames(lines) @ np.swapaxes(_frames(start), -1, -2)
    body = world["body"][0]
    for column, chain in enumerate(drape.names()):
        over = body
        for link, name in enumerate(chain):
            now = turned[:, column, link]
            turns = Rotation.from_matrix(np.swapaxes(over, -1, -2) @ now).as_quat()
            # A turn has two signs. From one moment to the next it keeps the one that is nearer, so nothing spins the long way round.
            turns[1:] *= np.cumprod(np.where((turns[1:] * turns[:-1]).sum(axis=1) < 0, -1, 1))[:, None]
            for pose, turn in zip(poses, turns):
                pose[name, "rotation"] = turn
            over = now
    return poses


def _frames(lines):
    """The axes of every link: down along it, across to its neighbours."""
    down = lines[:, :, 1:] - lines[:, :, :-1]
    down /= np.linalg.norm(down, axis=-1, keepdims=True)
    middle = (lines[:, :, 1:] + lines[:, :, :-1]) / 2
    across = np.roll(middle, -1, axis=1) - np.roll(middle, 1, axis=1)
    across -= (across * down).sum(axis=-1, keepdims=True) * down
    across /= np.maximum(np.linalg.norm(across, axis=-1, keepdims=True), 1e-9)
    return np.stack([across, down, np.cross(across, down)], axis=-1)
