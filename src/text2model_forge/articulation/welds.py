"""Welds: where a generated mesh joins body parts that move apart, and how to cut them.

Image-to-3D draws what the concept shows touching as one surface: a hand on the belt, an axe handle against the hip, a
shield rim on the thigh, a robe's hem over the feet, a cloak between the knees. Bone heat spreads weight along that
surface, so the join carries a blend of two parts that move apart (0.33 hand and 0.33 hip on the dwarf's belt bar), and
any motion stretches it into a web (18 December: 93 to 100% of the edges a D4 stress pose stretched past twice their
length lay on such blends, on four characters).

The cut follows the body's parts. The body (trunk and legs) is one part; each upper arm is a part, joined to the body at
its shoulder (the chest and neck); each forearm with its hand is a part, joined to its upper arm at the elbow. Two faces
that share an edge but belong to different parts, not at their joint, are a weld: the edge is cut, each side keeps its own copy of the vertices, and a vertex keeps weight only from the
parts its faces belong to. A weld cut all the way round leaves a hole on each side, which the caller caps; one that runs
into the elbow leaves a slit. Either moves cleanly; a web cannot.

Pure numpy, so the Blender worker and the tests run the same code."""
from __future__ import annotations

import numpy as np

# Legs stay with the trunk: a robe or a cloak between the knees is cloth, and bone heat's smooth blend moves it better than
# a slit (cutting there made the elf's leg pose stretch 34 times more, 18 December).
BODY = ("hips", "spine", "chest", "neck", "head", "hip_l", "hip_r", "knee_l", "ankle_l", "foot_l", "knee_r", "ankle_r", "foot_r")
PARTS = {"body": BODY, "upper_arm_l": ("shoulder_l",), "upper_arm_r": ("shoulder_r",),
         "arm_l": ("elbow_l", "wrist_l", "hand_l"), "arm_r": ("elbow_r", "wrist_r", "hand_r")}
# Where the parts may blend: a forearm with its upper arm at the elbow, an upper arm with the chest and neck at the shoulder.
# An upper arm against the flank is a weld like a hand on the belt (a knight's waist followed his arms, 18 December).
JOINTS = {frozenset(pair) for side in "lr" for pair in ((f"elbow_{side}", f"shoulder_{side}"), (f"shoulder_{side}", "chest"),
                                                        (f"shoulder_{side}", "neck"))}
PART_OF = {bone: part for part, bones in PARTS.items() for bone in bones}


# How far from a bone the body itself reaches, at most, as a share of the body's height: past it is something carried.
ENVELOPE = {"elbow": 0.09, "wrist": 0.09, "hand": 0.09, "shoulder": 0.11, "hip": 0.15, "knee": 0.11, "ankle": 0.11, "foot": 0.11,
            "hips": 0.22, "spine": 0.22, "chest": 0.22, "neck": 0.20, "head": 0.20}
CARRIED_SHARE = 0.25   # of a piece's vertices weighted mainly to one forearm or hand, for that arm to carry it
SMALLEST_PIECE = 0.003  # of the mesh's vertices


def segment_distances(points: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Distance of every point to every segment: (points, segments)."""
    axis = ends - starts
    length2 = np.maximum((axis * axis).sum(axis=1), 1e-12)
    out = np.empty((len(points), len(starts)))
    for j in range(len(starts)):                      # per bone: a (points, bones, 3) array is too large for a dense mesh
        rel = points - starts[j]
        t = np.clip(rel @ axis[j] / length2[j], 0.0, 1.0)
        out[:, j] = np.linalg.norm(rel - t[:, None] * axis[j], axis=1)
    return out


def carried_pieces(vertices: np.ndarray, faces, weights: np.ndarray, bone_names: list[str],
                   segments: dict[str, tuple[list[float], list[float]]], owners: np.ndarray | None = None) -> list[dict]:
    """What a forearm or a hand carries: each {bone, vertices, kind}. A sword in the fist, an axe, a shield strapped to
    the forearm, a wide sleeve: one solid thing, which a blend of several bones bends (a knight's sword took weight from
    the hand, wrist, forearm and upper arm at once, and his shield from the forearm and the hip, 18 December).

    A vertex is outside the body when it is farther from its nearest bone than the body reaches there (1.6 times the
    quarter of that bone's vertices nearest to it, at most ENVELOPE of the height). Outside vertices joined by edges are
    one piece. An arm carries the piece when CARRIED_SHARE of it is weighted mainly to that forearm or hand; it then
    moves with the hand bone (held: most of that weight is the wrist's or hand's; the bone the motion step grips with,
    `text2model_grip_bone`) or with the forearm (mounted). With the
    faces' ``owners``, a piece must also touch that forearm or hand: a plate on the upper arm that took some forearm
    weight is not torn off to float beside the elbow."""
    vertices = np.asarray(vertices, dtype=np.float64)
    weights = np.asarray(weights)
    height = float(np.ptp(vertices[:, 2])) or 1.0
    starts = np.array([segments[name][0] for name in bone_names], dtype=np.float64)
    ends = np.array([segments[name][1] for name in bone_names], dtype=np.float64)
    distance = segment_distances(vertices, starts, ends)
    nearest = distance.argmin(axis=1)
    reach = distance[np.arange(len(vertices)), nearest]
    envelope = np.empty(len(bone_names))
    for j, name in enumerate(bone_names):
        cap = ENVELOPE[name.split("_")[0]] * height
        mine = reach[nearest == j]
        envelope[j] = min(1.6 * float(np.percentile(mine, 25)), cap) if len(mine) else cap
    outside = reach > envelope[nearest]
    parent = np.arange(len(vertices))

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for (a, b) in _edge_faces(faces):
        if outside[a] and outside[b]:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for v in np.flatnonzero(outside).tolist():
        groups.setdefault(find(v), []).append(v)
    main = weights.argmax(axis=1)
    pieces = []
    for members in groups.values():
        if len(members) < max(12, SMALLEST_PIECE * len(vertices)):
            continue
        members = np.asarray(members)
        best = None
        for side in ("l", "r"):
            arm = [bone_names.index(f"{bone}_{side}") for bone in ("elbow", "wrist", "hand") if f"{bone}_{side}" in bone_names]
            if len(arm) < 3:
                continue
            counts = np.array([(main[members] == j).sum() for j in arm])
            if best is None or counts.sum() > best[1].sum():
                best = (side, counts)
        if best is None or best[1].sum() < CARRIED_SHARE * len(members):
            continue
        side, counts = best
        held = counts[1] + counts[2] >= counts[0]
        if owners is not None:
            mine = np.zeros(len(vertices), dtype=bool)
            mine[members] = True
            arm = {bone_names.index(f"{bone}_{side}") for bone in ("elbow", "wrist", "hand")}
            touches = False
            for index, face in enumerate(faces):
                corners = mine[np.asarray(face)]
                if corners.any() and corners.sum() * 2 <= len(corners) and int(owners[index]) in arm:
                    touches = True
                    break
            if not touches:
                continue
        pieces.append({"bone": f"hand_{side}" if held else f"elbow_{side}", "kind": "held" if held else "mounted", "vertices": members,
                       "reach_h": round(float(reach[members].max()) / height, 3)})
    return pieces


HOLDING_REACH = 0.08    # of the height: an item no nearer to a forearm or hand than this is not held (a sword on the back)
STRAPPED = ("shield", "buckler")      # what may sit on a forearm; anything else an arm carries is in its hand
SAME_POINT = 0.01       # of the height: how far a mesh vertex may lie from the labelled point it is read from
SAME_THING = 0.2        # of a guessed piece's vertices inside a found item, for the two to be one thing


def read_found(path) -> dict:
    """A held-item finder's file (npz): ``points`` on the character's surface (z up, facing -y, as Blender holds it), ``labels`` with 0
    for the body, ``names`` of the items 1, 2, ..."""
    with np.load(path, allow_pickle=False) as data:
        found = {"points": data["points"].astype(np.float64), "labels": data["labels"].astype(np.int64), "names": [str(n) for n in data["names"]]}
    if found["points"].ndim != 2 or found["points"].shape[1] != 3 or len(found["labels"]) != len(found["points"]):
        raise ValueError(f"{path}: held items need one label for each point")
    if len(found["labels"]) and not 0 <= found["labels"].min() <= found["labels"].max() <= len(found["names"]):
        raise ValueError(f"{path}: a label names no item")
    return found


def nearest_label(points: np.ndarray, cloud: np.ndarray, labels: np.ndarray, radius: float) -> np.ndarray:
    """The label of the nearest cloud point within ``radius`` of each point, else -1 (numpy only: Blender has no scipy)."""
    out = np.full(len(points), -1, dtype=np.int64)
    if not len(cloud) or not len(points):
        return out
    cells: dict[tuple, list[int]] = {}
    for index, cell in enumerate(map(tuple, np.floor(cloud / radius).astype(np.int64).tolist())):
        cells.setdefault(cell, []).append(index)
    groups: dict[tuple, list[int]] = {}
    for index, cell in enumerate(map(tuple, np.floor(points / radius).astype(np.int64).tolist())):
        groups.setdefault(cell, []).append(index)
    around = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    for (x, y, z), members in groups.items():
        near = [i for dx, dy, dz in around for i in cells.get((x + dx, y + dy, z + dz), ())]
        if not near:
            continue
        distance = np.linalg.norm(points[members][:, None] - cloud[near][None], axis=2)
        best = distance.argmin(axis=1)
        close = distance[np.arange(len(members)), best] <= radius
        out[np.asarray(members)[close]] = labels[np.asarray(near)[best[close]]]
    return out


def found_pieces(vertices: np.ndarray, bone_names: list[str], segments: dict[str, tuple[list[float], list[float]]],
                 found: dict) -> list[dict]:
    """The items a held-item finder marked, as ``carried_pieces`` gives them. ``found``: ``points`` (N, 3) on the character's surface in
    the same axes, ``labels`` (N) with 0 for the body and k for item k, ``names`` of the items. Each item goes whole to the hand of the
    arm it comes nearest to, a shield to that arm's forearm when it lies nearer to it (a staff runs along the forearm too, and
    stayed behind when the wrist turned). An item near no arm is worn, not held, and is left out."""
    vertices = np.asarray(vertices, dtype=np.float64)
    height = float(np.ptp(vertices[:, 2])) or 1.0
    label = nearest_label(vertices, np.asarray(found["points"], dtype=np.float64), np.asarray(found["labels"], dtype=np.int64), SAME_POINT * height)
    pieces = []
    for item, name in enumerate(found["names"], 1):
        members = np.flatnonzero(label == item)
        if len(members) < 12:
            continue
        reach = {}
        for bone in (f"{part}_{side}" for side in "lr" for part in ("elbow", "wrist", "hand")):
            if bone in segments and bone in bone_names:
                start, end = (np.array([point], dtype=np.float64) for point in segments[bone])
                reach[bone] = float(np.percentile(segment_distances(vertices[members], start, end), 5)) / height
        if not reach or min(reach.values()) > HOLDING_REACH:
            continue
        nearest = min(reach, key=reach.get)
        strapped = any(word in str(name).lower() for word in STRAPPED)
        side, held = nearest[-1], not (strapped and nearest.startswith("elbow"))
        if held and f"hand_{side}" not in bone_names:
            continue
        pieces.append({"bone": f"hand_{side}" if held else f"elbow_{side}", "kind": "held" if held else "mounted", "vertices": members,
                       "reach_h": round(reach[nearest], 3), "item": str(name)})
    return pieces


def pieces_with_found(guessed: list[dict], found: list[dict]) -> list[dict]:
    """The found items, and the guessed pieces that are something else (a wide sleeve). A guess that shares a found item's vertices is
    the same thing less well cut."""
    marked = {int(v) for piece in found for v in piece["vertices"]}
    return found + [piece for piece in guessed if sum(int(v) in marked for v in piece["vertices"]) <= SAME_THING * len(piece["vertices"])]


def _allowed(bone_names: list[str]) -> np.ndarray:
    """allowed[i, j]: a face owned by bone i lets its vertices keep weight on bone j (its part, and across its joint)."""
    n = len(bone_names)
    out = np.zeros((n, n), dtype=bool)
    for i, a in enumerate(bone_names):
        for j, b in enumerate(bone_names):
            out[i, j] = PART_OF.get(a) == PART_OF.get(b) or frozenset((a, b)) in JOINTS
    return out


def face_owners(weights: np.ndarray, faces: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """Each face's bone: the one with the most weight over its vertices."""
    return np.array([int(np.asarray(weights)[np.asarray(face)].sum(axis=0).argmax()) for face in faces], dtype=np.int64)


def _edge_faces(faces) -> dict[tuple[int, int], list[int]]:
    out: dict[tuple[int, int], list[int]] = {}
    for index, face in enumerate(faces):
        face = [int(v) for v in face]
        for a, b in zip(face, face[1:] + face[:1]):
            out.setdefault((a, b) if a < b else (b, a), []).append(index)
    return out


def tidy(faces, owners: np.ndarray, bone_names: list[str]) -> np.ndarray:
    """One region per part. A patch of trunk that touches a forearm is not torn off with the arm, and a patch of forearm
    surrounded by trunk is not torn out of it: every region but a part's largest takes the bone it borders most, until
    nothing changes (a patch can border another patch)."""
    owners = np.asarray(owners).copy()
    edge_faces = _edge_faces(faces)
    for _ in range(8):
        tidied = _tidy_once(owners, edge_faces, bone_names)
        if np.array_equal(tidied, owners):
            break
        owners = tidied
    return owners


def _tidy_once(owners: np.ndarray, edge_faces: dict[tuple[int, int], list[int]], bone_names: list[str]) -> np.ndarray:
    owners = owners.copy()
    part = np.array([PART_OF.get(bone_names[o], bone_names[o]) for o in owners])
    parent = np.arange(len(owners))

    def find(f: int) -> int:
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f

    for shared in edge_faces.values():
        for g in shared[1:]:
            if part[g] == part[shared[0]]:
                ra, rb = find(shared[0]), find(g)
                if ra != rb:
                    parent[ra] = rb
    region = np.array([find(f) for f in range(len(owners))])
    sizes = {r: int(n) for r, n in zip(*np.unique(region, return_counts=True))}
    largest: dict[str, int] = {}
    for r, n in sizes.items():
        p = part[r]
        if n > sizes.get(largest.get(p, -1), 0):
            largest[p] = r
    minor = {r for r in sizes if largest.get(part[r]) != r}
    if not minor:
        return owners
    border: dict[int, dict[int, int]] = {r: {} for r in minor}
    for shared in edge_faces.values():
        for f in shared:
            r = int(region[f])
            if r in minor:
                for g in shared:
                    if region[g] != r:
                        border[r][int(owners[g])] = border[r].get(int(owners[g]), 0) + 1
    for r in minor:
        if border[r]:
            owners[region == r] = max(border[r], key=border[r].get)
    return owners


def cut_edges(faces: list[np.ndarray] | np.ndarray, owners: np.ndarray, bone_names: list[str]) -> np.ndarray:
    """The edges (vertex pairs, sorted) between two faces of different parts that do not meet at their joint."""
    allowed = _allowed(bone_names)
    first: dict[tuple[int, int], int] = {}
    cuts: set[tuple[int, int]] = set()
    for index, face in enumerate(faces):
        face = [int(v) for v in face]
        for a, b in zip(face, face[1:] + face[:1]):
            key = (a, b) if a < b else (b, a)
            other = first.setdefault(key, index)
            if other != index:
                x, y = owners[index], owners[other]
                if not (allowed[x, y] and allowed[y, x]):
                    cuts.add(key)
    return np.array(sorted(cuts), dtype=np.int64).reshape(-1, 2)


def split(faces: np.ndarray, cuts: np.ndarray, vertex_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangles with the cut edges torn: (new faces, source vertex of every new vertex). Around each vertex, the faces
    that still share an uncut edge keep one copy; each group the cuts separate gets its own."""
    faces = np.asarray(faces, dtype=np.int64)
    cut = {tuple(edge) for edge in cuts.tolist()}
    around: dict[int, list[int]] = {}
    for f, face in enumerate(faces):
        for v in face:
            around.setdefault(int(v), []).append(f)
    source = list(range(vertex_count))
    out = faces.copy()
    touched = {int(v) for edge in cut for v in edge}
    for v in touched:
        fan = around.get(v, [])
        parent = {f: f for f in fan}

        def find(f: int) -> int:
            while parent[f] != f:
                parent[f] = parent[parent[f]]
                f = parent[f]
            return f

        by_neighbour: dict[int, list[int]] = {}
        for f in fan:
            for u in faces[f]:
                if int(u) != v:
                    by_neighbour.setdefault(int(u), []).append(f)
        for u, sharing in by_neighbour.items():
            if (min(u, v), max(u, v)) in cut:
                continue
            for f in sharing[1:]:
                parent[find(f)] = find(sharing[0])
        groups: dict[int, list[int]] = {}
        for f in fan:
            groups.setdefault(find(f), []).append(f)
        for group in list(groups.values())[1:]:
            copy = len(source)
            source.append(v)
            for f in group:
                out[f][faces[f] == v] = copy
    return out, np.asarray(source, dtype=np.int64)


def restrict(weights: np.ndarray, faces: list[np.ndarray] | np.ndarray, owners: np.ndarray, bone_names: list[str]) -> np.ndarray:
    """Each vertex keeps weight only on bones its faces' parts allow. A vertex left with none takes its faces' owner."""
    weights = np.asarray(weights, dtype=np.float64)
    allowed = _allowed(bone_names)
    mask = np.zeros_like(weights, dtype=bool)
    fallback = np.full(len(weights), -1, dtype=np.int64)
    for face, owner in zip(faces, owners):
        face = np.asarray(face)
        mask[face] |= allowed[owner]
        fallback[face] = np.where(fallback[face] < 0, owner, fallback[face])
    kept = np.where(mask, weights, 0.0)
    total = kept.sum(axis=1)
    empty = total <= 1e-6
    kept[empty] = 0.0
    rows = np.flatnonzero(empty & (fallback >= 0))
    kept[rows, fallback[rows]] = 1.0
    total = kept.sum(axis=1, keepdims=True)
    return np.divide(kept, total, out=weights.copy(), where=total > 0)


def open_loops(faces, owners: np.ndarray, bone_names: list[str], torn: set[int]) -> tuple[list[list[int]], int]:
    """The open edges the cut made (those touching ``torn``, the cut's vertices and their copies) as closed loops whose
    faces all belong to one part (a weld cut all the way round, as the dwarf's belt bars: each side gets a hole to cap),
    and how many open edges are left (a slit: a sleeve torn from a robe up to its elbow stays open on both sides). An
    opening the mesh already had is neither."""
    edge_faces = _edge_faces(faces)
    open_edges = [edge for edge, shared in edge_faces.items() if len(shared) == 1]
    neighbours: dict[int, list[int]] = {}
    for a, b in open_edges:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    part_of_edge = {edge: PART_OF.get(bone_names[owners[shared[0]]]) for edge, shared in edge_faces.items() if len(shared) == 1}
    seen: set[int] = set()
    loops, left = [], 0
    for start in neighbours:
        if start in seen:
            continue
        component, stack = [], [start]
        while stack:
            v = stack.pop()
            if v not in seen:
                seen.add(v)
                component.append(v)
                stack.extend(neighbours[v])
        if torn.isdisjoint(component):
            continue
        simple = all(len(neighbours[v]) == 2 for v in component)
        edges = {(min(a, b), max(a, b)) for a in component for b in neighbours[a]}
        if simple and len(component) >= 3 and len({part_of_edge[e] for e in edges}) == 1:
            loop, previous = [component[0]], None
            while len(loop) < len(component):
                step = next(n for n in neighbours[loop[-1]] if n != previous)
                previous = loop[-1]
                loop.append(step)
            loops.append(loop)
        else:
            left += len(edges)
    return loops, left


def carry(weights: np.ndarray, faces, owners: np.ndarray, pieces: list[dict], bone_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Weights and face owners with every carried piece given whole to its bone."""
    weights = np.array(weights, dtype=np.float64)
    owners = np.array(owners)
    inside = np.full(len(weights), -1, dtype=np.int64)
    for piece in pieces:
        bone = bone_names.index(piece["bone"])
        weights[piece["vertices"]] = 0.0
        weights[piece["vertices"], bone] = 1.0
        inside[piece["vertices"]] = bone
    for index, face in enumerate(faces):
        bones = inside[np.asarray(face)]
        if (bones >= 0).sum() * 2 > len(bones):          # most of the face's corners are the piece's
            owners[index] = int(bones[bones >= 0][0])
    return weights, owners


def components(faces, vertex_count: int) -> int:
    """How many connected pieces the faces make (vertices no face uses are not counted)."""
    parent = np.arange(vertex_count)

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    used = np.zeros(vertex_count, dtype=bool)
    for face in faces:
        face = [int(v) for v in face]
        used[face] = True
        root = find(face[0])
        for v in face[1:]:
            other = find(v)
            if other != root:
                parent[other] = root
    return len({find(int(v)) for v in np.flatnonzero(used)})


def separate(vertices: np.ndarray, triangles: np.ndarray, weights: np.ndarray, bone_names: list[str],
             segments: dict[str, tuple[list[float], list[float]]] | None = None, found: dict | None = None):
    """Give every carried piece to its bone and cut every weld of a triangle mesh: (vertices, triangles, weights, report).
    Capping is left to the caller. Without ``segments`` (the bones' heads and tails) only the welds are cut. ``found``: what a
    held-item finder marked (``found_pieces``), which goes before the guess."""
    owners = tidy(triangles, face_owners(weights, triangles), bone_names)
    pieces = carried_pieces(vertices, triangles, weights, bone_names, segments, owners) if segments else []
    if segments and found:
        pieces = pieces_with_found(pieces, found_pieces(vertices, bone_names, segments, found))
    weights, owners = carry(weights, triangles, owners, pieces, bone_names)
    cuts = cut_edges(triangles, owners, bone_names)
    torn, source = split(triangles, cuts, len(vertices))
    restricted = restrict(np.asarray(weights)[source], torn, owners, bone_names)
    touched = set(cuts.ravel().tolist()) | set(range(len(vertices), len(source)))
    loops, slit_edges = open_loops(torn, owners, bone_names, touched)
    return np.asarray(vertices)[source], torn, restricted, {
        "cut_edges": int(len(cuts)), "copied_vertices": int(len(source) - len(vertices)),
        "holes_to_cap": len(loops), "slit_edges": int(slit_edges), "components": components(torn, len(source)),
        "pieces": [{"bone": piece["bone"], "kind": piece["kind"], "vertices": int(len(piece["vertices"])), "reach_h": piece["reach_h"],
                    **({"item": piece["item"]} if "item" in piece else {})} for piece in pieces]}
