"""Compare archived D2 and D3 surfaces against three CPU-only cleanup experiments.

In a disposable environment with the project dependencies, install libigl==2.6.3,
manifold3d==4.0.0 and scikit-image==0.26.0. Example (repeat --d3 for other
archived cleanups of the *same* original, in the same coordinate frame):

    python scripts/compare_geometry_routes.py raw.glb --d3 cleaned.glb --output build/comparison

No worker, gate or run state is involved. All generated geometry is untextured.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont


def weld(mesh):
    """Re-index equal XYZ triples, leaving all faces, including repeats, intact."""
    vertices, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    return vertices, inverse.reshape(-1)[mesh.faces]


def edges(faces):
    pairs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).astype(np.int64)
    a, b = np.sort(pairs, axis=1).T
    _, n = np.unique(a * (b.max() + 1) + b, return_counts=True)
    return {"boundary": int((n == 1).sum()), "overused": int((n > 2).sum())}


def topology(mesh):
    import igl

    vertices, faces = weld(mesh)
    unique = np.unique(np.sort(faces, axis=1), axis=0)
    return {
        "triangles": len(mesh.faces),
        "area": float(mesh.area),
        "signed_volume": float(mesh.volume),
        "indexed": {"vertices": len(mesh.vertices), "pieces": igl.facet_components(mesh.faces)[0],
                    **edges(mesh.faces)},
        "xyz": {"vertices": len(vertices), "pieces": igl.facet_components(faces)[0],
                "repeated_faces": len(faces) - len(unique), **edges(faces)},
    }


def simplify(vertices, faces, span):
    import manifold3d as md

    manifold = md.Manifold(md.Mesh64(vertices.astype(np.float64), faces.astype(np.uint64)))
    if manifold.is_empty():
        raise ValueError(f"Manifold rejected the input ({manifold.status()})")
    result = manifold.simplify(span * 0.001)
    if result.is_empty():
        raise ValueError(f"Manifold simplification failed ({result.status()})")
    out = result.to_mesh64()
    return trimesh.Trimesh(out.vert_properties[:, :3], out.tri_verts, process=False)


def envelope(mesh, tree, span, resolution):
    """Intersect axis-wise first-to-last hit intervals to bridge thin or open shells."""
    from scipy import ndimage
    from skimage.measure import marching_cubes

    pitch = span / resolution
    origin = mesh.bounds[0] - 4 * pitch
    shape = np.ceil(mesh.extents / pitch).astype(int) + 9
    shell = np.zeros(shape, dtype=bool)
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        rays = np.zeros((shape[i] * shape[j], 3))
        rays[:, [i, j]] = np.indices((shape[i], shape[j])).reshape(2, -1).T
        direction = np.zeros_like(rays)
        direction[:, axis] = 1
        hits = tree.intersect_ray(mesh.vertices, mesh.faces, origin + pitch * rays, direction)
        plane = shell.transpose(i, j, axis)
        for k, crossings in enumerate(hits):
            row, col = divmod(k, shape[j])
            for _, distance, _, _ in crossings:
                plane[row, col, round(distance / pitch)] = True
    filled = np.ones_like(shell)
    for axis in range(3):
        filled &= np.maximum.accumulate(shell, axis=axis)
        reverse = np.maximum.accumulate(np.flip(shell, axis), axis=axis)
        filled &= np.flip(reverse, axis)
    filled = ndimage.binary_fill_holes(ndimage.binary_closing(filled))
    field = ndimage.gaussian_filter(filled.astype(np.float32), sigma=0.55)
    v, f, _, _ = marching_cubes(field, level=0.45, gradient_direction="ascent",
                                allow_degenerate=False)
    return simplify(origin + pitch * v.astype(float), f, span)


def fit(shell, original, tree, pitch):
    """Smooth staircase edges without snapping across wide gaps in the source."""
    neighborhood = trimesh.smoothing.laplacian_calculation(shell)
    vertices = np.asarray(shell.vertices)
    for _ in range(2):
        squared, _, closest = tree.squared_distance(original.vertices, original.faces, vertices)
        near = np.where((squared < (1.5 * pitch) ** 2)[:, None], closest, vertices)
        proposed = 0.30 * vertices + 0.35 * (neighborhood @ vertices) + 0.35 * near
        # Revert vertices of a reversed face and recheck affected neighbors.
        # Use the same coordinate precision as the exported GLB.
        for _ in range(5):
            candidate = trimesh.Trimesh(proposed.astype(np.float32), shell.faces, process=False)
            flipped = (candidate.face_normals * shell.face_normals).sum(axis=1) <= 0
            if not flipped.any():
                break
            pinned = shell.faces[flipped].ravel()
            proposed[pinned] = vertices[pinned]
        else:
            raise ValueError("Fit would collapse or reverse a face")
        vertices = proposed
    return candidate


def view(mesh, tree, center, span, angle, size):
    """Orthographic two-sided raycast. No independent rescaling or fitting."""
    cosine, sine = np.cos(angle), np.sin(angle)
    eye = np.array([sine, 0, cosine])
    right = np.array([cosine, 0, -sine])
    a = ((np.arange(size) + 0.5) / size - 0.5) * span * 1.1
    u, v = np.meshgrid(a, -a)
    origins = center + eye * span + u.reshape(-1, 1) * right + v.reshape(-1, 1) * [0, 1, 0]
    directions = np.tile(-eye, (len(origins), 1))
    indices, depth, _ = tree.intersect_ray_first(mesh.vertices, mesh.faces, origins, directions)
    keep = indices >= 0
    depth[~keep] = np.nan
    normals = mesh.face_normals[indices[keep]]
    normals = np.where((normals @ eye < 0)[:, None], -normals, normals)
    light = 0.6 * eye - 0.4 * right + [0, 0.69, 0]
    intensity = 0.3 + 0.7 * np.maximum(0, normals @ light)
    rgb = np.full((len(indices), 3), [20, 29, 39], dtype=np.uint8)
    rgb[keep] = intensity[:, None] * [201, 225, 234]
    gaps = None
    if angle == 0:
        hits = tree.intersect_ray(mesh.vertices, mesh.faces, origins[keep], directions[keep])
        intervals = []
        for crossings in hits:
            if len(crossings) >= 2:
                first, second = sorted(hit[1] for hit in crossings)[:2]
                intervals.append((second - first) / span)
        gaps = {
            "visible": len(hits), "at_least_two_hits": len(intervals),
            "close_hit_fraction": sum(t <= 0.002 for t in intervals) / len(hits) if hits else None,
            "median_interval": float(np.median(intervals)) if intervals else None,
        }
    return depth.reshape(size, size) / span, rgb.reshape(size, size, 3), gaps


def compare(reference, candidate):
    a, b = np.isfinite(reference), np.isfinite(candidate)
    common = a & b
    delta = np.abs(reference - candidate)
    changed = common & (delta > 0.01)
    return {
        "iou": float(common.sum() / (a | b).sum()) if (a | b).any() else None,
        "missing": int((a & ~b).sum()), "added": int((b & ~a).sum()),
        "overlap": int(common.sum()), "depth_changed": int(changed.sum()),
        "depth_changed_fraction": float(changed.sum() / common.sum()) if common.any() else None,
        "depth_p95": float(np.percentile(delta[common], 95)) if common.any() else None,
    }


def delta_image(reference, candidate):
    a, b = np.isfinite(reference), np.isfinite(candidate)
    rgb = np.full((*reference.shape, 3), [20, 29, 39], dtype=np.uint8)
    rgb[a & b] = [84, 100, 114]
    rgb[a & ~b] = [255, 100, 100]
    rgb[b & ~a] = [66, 218, 222]
    rgb[a & b & (np.abs(reference - candidate) > 0.01)] = [255, 194, 75]
    return rgb


def board(rows, output, size):
    tile = 200
    canvas = Image.new("RGB", (tile + 4 * size, 80 + size * len(rows)), "#101821")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, color="white", height=16):
        draw.text((x, y), text, fill=color, font=ImageFont.load_default(size=height))

    label(14, 10, "Geometry comparison", height=19)
    label(250, 12, "D2 only", "#ff6464")
    label(350, 12, "Added", "#42dade")
    label(440, 12, "Depth change > 1% of D2 span", "#ffc24b")
    for j, name in enumerate(("+Z", "+X", "-Z", "+Z vs D2")):
        label(tile + j * size + 8, 49, name)
    for i, (name, data, images) in enumerate(rows):
        y = 80 + i * size
        label(14, y + 10, name)
        label(14, y + 42, f"{data['triangles']:,} triangles", "#ced9e1")
        pieces = data["indexed"]["pieces"]
        label(14, y + 67, f"{pieces:,} {'piece' if pieces == 1 else 'pieces'}", "#ced9e1")
        label(14, y + 92, f"{data['mean_iou']:.2%} mean IoU", "#ced9e1")
        for j, rgb in enumerate(images):
            canvas.paste(Image.fromarray(rgb), (tile + j * size, y))
    canvas.save(output)


def audit(raw, archived, output, resolution=256, size=352):
    import igl

    targets = {(output / f"{name}.glb").resolve() for name in ("manifold", "envelope", "fitted")}
    for source in [raw, *archived]:
        if source.resolve() in targets:
            raise ValueError("Choose a separate output directory to avoid overwriting an input.")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "packages": {p: version(p) for p in ("trimesh", "numpy", "libigl", "scipy",
                                             "scikit-image", "manifold3d", "pillow")},
        "resolution": resolution, "image_size": size,
        "methods": {
            "span": "Longest side of the D2 axis-aligned bounding box in GLB coordinates.",
            "indexed": "Original vertex indices. Pieces are edge-connected face sets.",
            "xyz": "Weld exact positions, retaining faces. Repeated faces ignore winding.",
            "edges": "Undirected edge count with one (boundary) or >2 (overused) occurrences.",
            "signed_volume": "Surface integral only. Cancellation and open edges can bias it.",
            "Manifold": "Weld XYZ, reconstruct via Manifold, simplify with tolerance 0.001 span.",
            "Envelope": "XYZ crossing grid, three-axis interval intersection, one closing step, "
                        "hole fill, Gaussian sigma 0.55, marching cubes 0.45, same Manifold "
                        "simplification. Can merge separate surfaces and fill concavities.",
            "Fitted": "Two updates of Envelope vertices. Combine 30% current position, 35% "
                      "neighbor average, 35% closest D2 point if within 1.5 grid cells "
                      "(otherwise current). Revert updates that flip normals. No self-intersection test.",
            "mean_iou": "Mean silhouette IoU against D2 from +Z, +X, -Z, -X, two-sided.",
            "depth": "Visible first-hit distances divided by span. Depth change >0.01 on overlap.",
            "front_hits": "Fraction of visible +Z rays with first two crossings within 0.002 "
                          "span, including duplicates. This is not physical thickness.",
            "limits": "Geometry only. No semantic, texture, weight, motion or export qualification.",
        },
        "routes": {},
    }
    rows = []
    reference = None

    def measure(label, mesh, path):
        nonlocal reference
        tree = igl.AABB()
        tree.init(mesh.vertices, mesh.faces)
        views = [view(mesh, tree, center, span, i * np.pi / 2, size) for i in range(4)]
        depths = np.stack([v[0] for v in views])
        if reference is None:
            reference = depths
        scores = [compare(a, b) for a, b in zip(reference, depths)]
        name = path.name
        for parent in path.parents:
            if parent.name in {"D2_geometry", "D3_cleanup"}:
                name = path.relative_to(parent.parent).as_posix()
                break
        data = {**topology(mesh), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "file": name, "mean_iou": float(np.mean([s["iou"] for s in scores])),
                "front_hits": views[0][2],
                "views": dict(zip(("+Z", "+X", "-Z", "-X"), scores)),
                "pooled": compare(reference, depths)}
        report["routes"][label] = data
        images = [v[1] for v in views[:3]] + [delta_image(reference[0], depths[0])]
        rows.append((label, data, images))
        return tree

    original = trimesh.load(raw, force="mesh", process=False)
    center, span = original.bounds.mean(axis=0), float(original.extents.max())
    report["span"] = span
    tree = measure("D2", original, raw)
    for i, path in enumerate(archived, start=1):
        iteration = path.parent.parent.name
        label = f"D3 {iteration}" if iteration.startswith("iteration-") else f"Archived D3 #{i}"
        if label in report["routes"]:
            raise ValueError(f"Ambiguous input label {label}")
        measure(label, trimesh.load(path, force="mesh", process=False), path)

    def experiment(name, operation):
        try:
            mesh = operation()
        except ValueError as error:
            report["routes"][name] = {"error": str(error)}
            return None
        path = output / (name.lower() + ".glb")
        mesh.export(path)
        result = trimesh.load(path, force="mesh", process=False)
        measure(name, result, path)
        return result

    experiment("Manifold", lambda: simplify(*weld(original), span))
    shell = experiment("Envelope", lambda: envelope(original, tree, span, resolution))
    if shell is not None:
        experiment("Fitted", lambda: fit(shell, original, tree, span / resolution))
    board(rows, output / "comparison.png", size)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--d3", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=256)
    args = parser.parse_args()
    if not 32 <= args.resolution <= 512:
        parser.error("--resolution must be between 32 and 512")
    audit(args.raw, args.d3, args.output, args.resolution)
