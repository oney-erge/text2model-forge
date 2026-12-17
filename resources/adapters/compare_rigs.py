"""Compare rigs of the same meshes (plan W6): are the joints inside the body?

    python compare_rigs.py --out DIR NAME=RIGGED.glb[,RIGGED2.glb] ...

Each argument names one character and its rigged files, one per rigger, in the same order for every character
(``--riggers template,skintokens``). A rig passes when at least 90% of its joints are inside the body (the test the
training data uses, ``learn.anatomy_data.joints_inside``, in body heights). Writes ``rigs.json``, ``rigs.md`` and one
picture per character: front and side, mesh points grey, joints green inside and red outside."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from text2model_forge.learn.anatomy_data import joints_inside, sample_surface
from text2model_forge.learn.creature_packs import _accessor, _document

PASS_SHARE = 0.9


def _local(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    out = np.eye(4)
    out[:3, :3] = rotation * np.asarray(node.get("scale", (1.0, 1.0, 1.0)))[None, :]
    out[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return out


def read_rig(path: Path) -> dict:
    """The largest skinned mesh of a GLB and its skin: vertices, faces, joint names, joint rest positions and parents, all in
    the mesh's own space (joints from the inverse bind matrices, so a file's node transforms cannot move them off)."""
    doc, blob = _document(Path(path).read_bytes())
    nodes = doc["nodes"]
    parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    best = None
    for node in nodes:
        if "mesh" not in node or "skin" not in node:
            continue
        vertices, faces = [], []
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            if primitive.get("mode", 4) != 4:
                continue
            points = _accessor(doc, blob, primitive["attributes"]["POSITION"])
            index = (_accessor(doc, blob, primitive["indices"])[:, 0].astype(np.int64) if "indices" in primitive
                     else np.arange(len(points)))
            faces.append(index.reshape(-1, 3) + sum(len(v) for v in vertices))
            vertices.append(points)
        if vertices and (best is None or sum(map(len, vertices)) > len(best[0])):
            best = (np.concatenate(vertices), np.concatenate(faces), node["skin"])
    if best is None:
        raise ValueError(f"{path}: no skinned mesh")
    vertices, faces, skin_index = best
    skin = doc["skins"][skin_index]
    joints = skin["joints"]
    if "inverseBindMatrices" in skin:
        inverse = _accessor(doc, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        places = np.linalg.inv(inverse)[:, :3, 3]
    else:                                                       # no bind matrices: the joints' rest transforms
        world = {}

        def at(i: int) -> np.ndarray:
            if i not in world:
                world[i] = (at(parent[i]) if i in parent else np.eye(4)) @ _local(nodes[i])
            return world[i]

        places = np.stack([at(j)[:3, 3] for j in joints])
    position = {j: n for n, j in enumerate(joints)}
    parents = []
    for j in joints:
        k = parent.get(j)
        while k is not None and k not in position:
            k = parent.get(k)
        parents.append(position[k] if k is not None else -1)
    return {"vertices": vertices, "faces": faces, "names": [nodes[j].get("name", f"joint_{j}") for j in joints],
            "joints": places, "parents": parents}


def check(rig: dict, *, samples: int = 40000, seed: int = 0) -> dict:
    """Share of joints inside the body, with the body's height as the unit (glTF: y up)."""
    vertices = rig["vertices"]
    height = float(np.ptp(vertices[:, 1])) or 1.0
    points, _, _ = sample_surface(vertices / height, rig["faces"], samples, np.random.default_rng(seed))
    inside = joints_inside(points, rig["joints"] / height)
    return {"joints": len(inside), "inside": int(inside.sum()), "share": round(float(inside.mean()), 3),
            "pass": bool(inside.mean() >= PASS_SHARE), "outside": [n for n, ok in zip(rig["names"], inside) if not ok],
            "_points": points, "_inside": inside}


def picture(out: Path, title: str, rigs: dict[str, dict], checks: dict[str, dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2 * len(rigs), figsize=(3.2 * 2 * len(rigs), 4.2), squeeze=False)
    for column, (rigger, rig) in enumerate(rigs.items()):
        result = checks[rigger]
        height = float(np.ptp(rig["vertices"][:, 1])) or 1.0
        joints, points = rig["joints"] / height, result["_points"]
        for view, (a, b) in enumerate(((0, 1), (2, 1))):
            axis = axes[0][2 * column + view]
            axis.scatter(points[::8, a], points[::8, b], s=0.3, color="#bbbbbb")
            for child, mother in enumerate(rig["parents"]):
                if mother >= 0:
                    axis.plot(joints[[mother, child], a], joints[[mother, child], b], color="#333333", linewidth=0.8)
            colours = np.where(result["_inside"], "#1e8449", "#c0392b")
            axis.scatter(joints[:, a], joints[:, b], s=9, c=colours, zorder=3)
            axis.set(aspect="equal", xticks=[], yticks=[])
            axis.set_title(f"{rigger} {'front' if view == 0 else 'side'}: {result['inside']}/{result['joints']} inside", fontsize=8)
    figure.suptitle(title, fontsize=9)
    figure.tight_layout()
    figure.savefig(out, dpi=90)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--riggers", default="template,skintokens")
    parser.add_argument("characters", nargs="+", help="NAME=RIGGED.glb,RIGGED2.glb (one file per rigger; '-' when it failed)")
    args = parser.parse_args()
    riggers = args.riggers.split(",")
    args.out.mkdir(parents=True, exist_ok=True)
    table = {}
    for item in args.characters:
        name, files = item.split("=", 1)
        rigs, checks = {}, {}
        for rigger, file in zip(riggers, files.split(","), strict=True):
            if file == "-":
                table.setdefault(name, {})[rigger] = {"pass": False, "error": "no rig"}
                continue
            try:
                rigs[rigger] = read_rig(Path(file))
                checks[rigger] = check(rigs[rigger])
            except Exception as error:                          # a rig that cannot be read fails, with its reason
                table.setdefault(name, {})[rigger] = {"pass": False, "error": f"{type(error).__name__}: {error}"[:200]}
                continue
            table.setdefault(name, {})[rigger] = {k: v for k, v in checks[rigger].items() if not k.startswith("_")} | {"file": file}
        if rigs:
            picture(args.out / f"{name}.png", name, rigs, checks)
    (args.out / "rigs.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    lines = ["| Character | " + " | ".join(riggers) + " |", "|---|" + "---|" * len(riggers)]
    for name, row in table.items():
        cells = []
        for rigger in riggers:
            r = row.get(rigger, {})
            cells.append(r.get("error") or f"{'pass' if r['pass'] else 'FAIL'} {r['inside']}/{r['joints']}"
                         + (f" (out: {', '.join(r['outside'][:4])})" if r["outside"] else ""))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    totals = [sum(bool(row.get(r, {}).get("pass")) for row in table.values()) for r in riggers]
    lines.append("| **passed** | " + " | ".join(f"**{t} of {len(table)}**" for t in totals) + " |")
    (args.out / "rigs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
