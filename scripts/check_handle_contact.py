"""Replay the baked hand, wrist seams and carried prop at all weapon keys and substeps.

    python scripts/check_handle_contact.py path/to/handling-take --output carry.json

The take contains asset.glb and its handling.json receipt. No renderer is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from text2model_forge.asset_language.cape_contact import _overlap
from text2model_forge.asset_language.hand_contact import _depth
from text2model_forge.asset_language.handling_audit import (
    _Tree, _candidate_pairs, _matrices, _order, _rigid, _skin, _world,
)
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _read


def _extent_overlap(normals, low, high, other):
    """Conservative separating planes for an entire block of sampled positions."""
    a, b = low*normals[:, None], high*normals[:, None]
    lower = np.minimum(a, b).sum(axis=2).min(axis=1)
    upper = np.maximum(a, b).sum(axis=2).max(axis=1)
    projected = np.einsum("ijk,ik->ij", other, normals)
    return (upper >= projected.min(axis=1)-1.e-9) & (lower <= projected.max(axis=1)+1.e-9)


def _normals(t):
    n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-14)


def _contacts(prop, tri, local):
    """The prop is static in its frame. Cull whole intervals before testing each frame."""
    lo, hi = local.min(axis=0), local.max(axis=0)
    bounds = lo[tri].min(axis=1), hi[tri].max(axis=1)
    hand = _Tree(local[0][tri], np.arange(len(tri)), bounds=bounds)
    i, j = _candidate_pairs(prop, hand)
    if not len(i):
        return
    x = prop.triangles[i]
    y = tri[j]
    possible = (_extent_overlap(_normals(local[0][y]), lo[y], hi[y], x)
                & _extent_overlap(_normals(x), lo[y], hi[y], x))
    if not possible.any():
        return
    i, y = i[possible], y[possible]
    for n, xyz in enumerate(local):
        a, b = prop.triangles[i], xyz[y]
        hit = _overlap(a, b)
        if hit.any():
            yield n, i[hit], _depth(a[hit], b[hit])


def _gaps(local, edges):
    """Signed distance uses the smooth reference cylinder, independent of actual mesh overlap."""
    xz = local[:, :, [0, 2]]
    low, high = xz.min(axis=0)[edges].min(axis=1), xz.max(axis=0)[edges].max(axis=1)
    bound = np.linalg.norm(np.maximum(low, 0)+np.minimum(high, 0), axis=1)
    # An actual vertex closest to the axis gives an upper bound for each frame.
    limit = np.linalg.norm(xz, axis=2).min(axis=1).max()
    a, b = xz[:, edges[bound <= limit+1.e-9]].transpose(2, 0, 1, 3)
    d = b-a
    t = np.clip(-np.sum(a*d, axis=2)/np.maximum(np.sum(d*d, axis=2), 1.e-16), 0., 1.)
    return np.linalg.norm(a+t[:, :, None]*d, axis=2).min(axis=1)


def _edges(tri):
    return np.vstack([tri[:, :2], tri[:, 1:], tri[:, [2, 0]]])


def _subdivide(keys, count):
    ticks = keys[:-1, None] + np.diff(keys)[:, None]*np.arange(count)/count
    return np.r_[ticks.ravel(), keys[-1]]


def _carry(clip, report, count):
    nodes = clip.doc["nodes"]
    prop, = [i for i, n in enumerate(nodes) if n.get("name") == report["part"]]
    hand, = [i for i, n in enumerate(nodes) if n.get("name") == "articulated_hand"]
    socket, = [i for i, n in enumerate(nodes) if n.get("name") == report["socket"]]
    phase, = [e for e in report["events"] if e["phase"] == "perform"]
    keys = clip.times[clip.tracks[prop, "translation"][0]]
    keys = keys[(keys >= phase["start"]-1.e-6) & (keys <= phase["end"]+1.e-6)]
    if len(keys) < 2:
        raise ValueError("missing root-space weapon keys")
    times = _subdivide(keys, count)
    geometry, labels = _rigid(clip, prop)
    order = _order(geometry)
    tree = _Tree(geometry, order)
    labels = labels[order]
    radius = report["hand"]["closed_contact_radius_m"]
    p, r = _world(clip, prop, times)
    s, sr = _world(clip, socket, times)
    offsets = np.einsum("nij,nj->ni", sr.transpose(0, 2, 1), p-s)
    drift = np.linalg.norm(offsets-offsets[0], axis=1)
    hits, gaps = [], []
    for start in range(0, len(times), 192):
        block = slice(start, start+192)
        matrices = _matrices(clip, hand, times[block])
        (points, tri), = _skin(clip, hand, times[block], matrices)
        local = (points-p[block, None]) @ r[block]
        if not start:
            hand_order = _order(local[0][tri])
            edges = _edges(tri)
        gaps.extend(_gaps(local, edges)-radius)
        for n, ids, depth in _contacts(tree, tri[hand_order], local):
            i = start+n
            for part in np.unique(labels[ids]):
                group = depth[labels[ids] == part]
                hits.append(dict(sample=i, time_s=float(times[i]), part=str(part), count=len(group),
                                 max_depth_m=float(group.max()), key=i % count == 0))
    gaps = np.asarray(gaps)
    serious = [x for x in hits if x["max_depth_m"] > 1.e-6]
    return dict(interval_s=[float(times[0]), float(times[-1])], samples=len(times),
                motion_keys=len(keys), samples_per_prop_key=count,
                prop_triangles_by_part={str(k): int((labels == k).sum()) for k in np.unique(labels)},
                hand_triangles=len(tri), max_mount_drift_m=float(drift.max()),
                max_key_drift_m=float(drift[::count].max()),
                cylinder_clearance_range_m=[float(gaps.min()), float(gaps.max())],
                cylinder_clearance_keys_m=[float(gaps[::count].min()), float(gaps[::count].max())],
                exact_mesh_hits_above_1um=len({h["sample"] for h in serious}),
                mesh_hits_above_1um_at_keys=len({h["sample"] for h in serious if h["key"]}),
                mesh_hits_all=len(hits), worst=sorted(hits, key=lambda h: -h["max_depth_m"])[:10],
                passed=not serious and float(drift.max()) < .001)


def _wrist_edge_pairs(clip, body, hand):
    """Find all open edges of the fitted patch and require matching reversed body edges."""
    def read(p):
        xyz = _array(clip.doc, clip.blob, p["attributes"]["POSITION"], 3)
        tri = _array(clip.doc, clip.blob, p["indices"], 1).reshape(-1, 3)
        return xyz, _edges(tri)

    xyz, edges = read(hand)
    _, index, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = edges[index[count == 1]]
    if not len(boundary) or np.any(count > 2):
        raise ValueError("invalid fitted wrist topology")
    donor, strips = read(body)
    # Reverse the winding and match by position because UVs may split a
    # vertex. Check both copies independently when they land on different UVs.
    expected = {(tuple(xyz[b]), tuple(xyz[a])): (int(b), int(a)) for a, b in boundary}
    if len(expected) != len(boundary):
        raise ValueError("duplicated wrist boundary")
    near = np.all((donor >= xyz.min(axis=0)) & (donor <= xyz.max(axis=0)), axis=1)
    pairs = set()
    for a, b in strips[near[strips].all(axis=1)]:
        edge = expected.pop((tuple(donor[a]), tuple(donor[b])), None)
        if edge is not None:
            pairs.update([(int(a), edge[0]), (int(b), edge[1])])
    if expected:
        raise ValueError(f"{len(expected)} wrist edges do not join the body")
    return np.array(sorted(pairs)).T, len(boundary)


def _rows(clip, node, primitive, indices):
    """Read only the selected wrist vertices of each morph target."""
    attrs = primitive["attributes"]

    def values(key, width):
        return _array(clip.doc, clip.blob, attrs[key], width)[indices]

    targets = primitive.get("targets", [])
    deltas = np.asarray([_array(clip.doc, clip.blob, t["POSITION"], 3)[indices] for t in targets])
    mesh = clip.doc["meshes"][clip.doc["nodes"][node]["mesh"]]
    default = tuple(mesh.get("weights", [0.]*len(targets)))
    return node, values("POSITION", 3), values("JOINTS_0", 4), values("WEIGHTS_0", 4), deltas, default


def _points(clip, data, times, transforms):
    node, base, joints, weights, deltas, default = data
    xyz = np.broadcast_to(base, (len(times), *base.shape)).astype(float)
    if len(deltas):
        controls = clip.sample(node, "weights", times, default)
        xyz += (controls @ deltas.reshape(len(deltas), -1)).reshape(xyz.shape)
    result = np.zeros_like(xyz)
    for joint in np.unique(joints):
        w = np.sum(weights*(joints == joint), axis=1)
        m = transforms[:, joint]
        result += (xyz @ m[:, :, :3].transpose(0, 2, 1) + m[:, None, :, 3])*w[:, None]
    return result


def _wrists(clip, count):
    """Check each wrist independently before skinning and across the entire take."""
    nodes = clip.doc["nodes"]
    patches = {}
    body, = [i for i, n in enumerate(nodes) if n.get("skin") == 0 and n.get("name") != "articulated_hand"]
    surface = clip.doc["meshes"][nodes[body]["mesh"]]["primitives"][0]
    times = _subdivide(clip.grid, count)
    for i, n in enumerate(nodes):
        if "skin" not in n:
            continue
        for p in clip.doc["meshes"][n["mesh"]]["primitives"]:
            socket = p.get("extras", {}).get("fitted_hand")
            if socket:
                patches[socket] = i, p
    if set(patches) != {"hand_l", "hand_r"}:
        raise ValueError("expected two fitted hands")
    results = {}
    for side, (node, patch) in patches.items():
        (src, dst), n_edges = _wrist_edge_pairs(clip, surface, patch)
        left = _rows(clip, body, surface, src)
        right = _rows(clip, node, patch, dst)
        peak = 0.
        worst = None
        for start in range(0, len(times), 512):
            t = times[start:start+512]
            matrices = _matrices(clip, body, t)
            other = matrices if nodes[node]["skin"] == 0 else _matrices(clip, node, t)
            gap = np.linalg.norm(_points(clip, left, t, matrices)-_points(clip, right, t, other), axis=2)
            if not np.isfinite(gap).all():
                raise ValueError("non-finite wrist gap")
            if gap.max() > peak:
                peak = float(gap.max())
                worst = float(t[gap.max(axis=1).argmax()])
        results[side] = dict(matched_edges=n_edges, shared_vertices=len(np.unique(dst)),
                             checked_uv_pairs=len(dst), samples=len(times),
                             max_posed_gap_m=peak, worst_s=worst, passed=peak <= 1.e-6)
    return results


def check(directory: Path, subdivisions: int = 2) -> dict:
    if not 1 <= subdivisions <= 16:
        raise ValueError("expected 1 to 16 samples per key interval")
    source = (directory/"asset.glb").read_bytes()
    report = json.loads((directory/"handling.json").read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256(source).hexdigest()
    if digest != report["asset_sha256"]:
        raise ValueError("asset differs from handling receipt")
    clip = _read(source, report["asset"])
    result = _carry(clip, report, subdivisions)
    wrists = _wrists(clip, subdivisions)
    result.update(source="asset.glb", sha256=digest, asset=report["asset"], socket=report["socket"],
                  wrists=wrists, visual_approval=False,
                  method="Triangle separation in the prop frame during performance. Both wrist boundaries "
                         "checked across all animation keys and requested interpolants. Smooth cylinder "
                         "clearance is diagnostic and separate from actual weapon triangle intersections.")
    result["passed"] &= all(r["passed"] for r in wrists.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--subdivisions", type=int, default=2)
    args = parser.parse_args()
    result = check(args.take, args.subdivisions)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
