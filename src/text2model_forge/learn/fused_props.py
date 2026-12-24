"""D4 Source B: synthetic fused props for T1 (``docs/data-curation-plan.md`` 10.0, 10.2–10.4).

T1 run 2 called the whole warrior statue rigid: it had never seen a weapon or a cape welded into a body.
This module makes such statues from rigged characters with known truth:

1. pick a prop (a held-out or training weapon, or a procedural one), a hand and a roll, and place the
   prop's grip in the hand (:func:`place_in_hand`);
2. half the time add a cape across the shoulders behind the neck (:func:`cape_for`);
3. merge, and fuse the result into one watertight surface with Blender's voxel remesh
   (``resources/adapters/articulation_fuse.py``), the way image-to-3D output welds a sword to a hand;
4. carry the truth onto the statue: body ``skin`` (or the body's own static labels), prop
   ``rigid_held``, cape ``cloth``; skin weights by nearest vertex, the prop one-hot to its hand;
5. sample surface points with normals and write a record in ``anatomy_data.convert_record``'s format,
   plus ``fused``, ``variant`` and ``parent_uuid``.

Characters come from Articulation-XL2.0 items (:func:`character_from_axl`). Their up axis differs from
asset to asset, so every direction is read from the joints: up from the hips to the head, left from the
right shoulder to the left one.

Builder choices waiting for the reviewer's sign-off (each is a keyword argument):

- prop length is a fraction of the body height, 0.3–1.2 (the plan's "of the forearm length" would make
  every prop a dagger);
- the grip sits a palm's width past the wrist (``palm_offset_h``), not on the wrist joint;
- blades, shafts and capes are at least two voxels thick, or the remesh loses them;
- characters with Mixamo auto-rig joint names, prefixed or stripped, are always refused (rule 1.1).
"""
from __future__ import annotations

import json
import math
import random
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..articulation.assembly import cloth_panel, merge_parts, place_prop
from ..articulation.skeletons import mixamo_skeleton, normalize_bone_name
from ..paths import resource_root
from .anatomy_data import _parents, joint_vocab_index, joints_inside_fraction, sample_surface, static_behaviour
from .autolabel import BEHAVIOUR_CLASSES, transfer_labels

SOURCE_ID = "forge-fused-props"
PROCEDURAL_SOURCE = "forge-procedural-props"
QUATERNIUS_SOURCE = "quaternius-lowpoly-medieval-weapons"
KAYKIT_SOURCE = "kaykit-adventurers"
HELD = BEHAVIOUR_CLASSES.index("rigid_held")
CLOTH = BEHAVIOUR_CLASSES.index("cloth")
REQUIRED_JOINTS = ("head", "neck", "upper_arm_l", "upper_arm_r", "lower_arm_l", "lower_arm_r", "hand_l", "hand_r",
                   "thigh_l", "thigh_r")
ADAPTER = resource_root() / "adapters" / "articulation_fuse.py"


# ---------------------------------------------------------------- props

@dataclass
class Prop:
    """A prop mesh with its grip: the handle centre and the axis from the grip toward the business end."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    grip_point: np.ndarray
    grip_axis: np.ndarray
    source: str
    licence: str
    kind: str = "weapon"


# Long-axis length by prop kind, in body heights (reviewer, 10 December). One 0.3-1.2 range for every prop made daggers
# longer than the character and shields three-quarters of the statue; these follow real sizes with room for fantasy.
SIZE_H = {"dagger": (0.15, 0.3), "wand": (0.15, 0.3), "sword": (0.4, 0.9), "katana": (0.45, 0.8), "blade": (0.4, 0.9),
          "axe": (0.35, 0.9), "club": (0.35, 0.7), "hammer": (0.35, 0.8), "crossbow": (0.3, 0.55),
          "shield": (0.3, 0.55), "staff": (0.8, 1.2), "spear": (0.9, 1.3)}


# The prop's angle to the forearm (reviewer, 10 December): a fist grips across a shaft, so most statues hold the prop
# near 90° to the forearm; the rest hold it nearly in line, as in a thrust. Always in line taught "a rigid thing that
# continues the arm", which a warrior holding a sword forward or down does not show.
GRIP_FRACTION, TILT_GRIP_DEG, TILT_THRUST_DEG = 0.7, (60.0, 90.0), (0.0, 30.0)


def held_out_props(names: list[str], *, count: int = 5, seed: int = 1729) -> list[str]:
    """The weapons kept out of every train variant (plan 10.2), chosen once and recorded in ``splits.json``."""
    return sorted(random.Random(seed).sample(sorted(names), min(count, len(names))))


def load_obj(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a Wavefront OBJ (polygons fan-triangulated; texture and normal indices ignored)."""
    vertices, faces = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(value) for value in parts[1:4]])
        elif parts[0] == "f":
            index = []
            for token in parts[1:]:
                value = int(token.split("/")[0])
                index.append(value - 1 if value > 0 else len(vertices) + value)
            faces += [[index[0], index[k], index[k + 1]] for k in range(1, len(index) - 1)]
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def grip_from_shape(vertices: np.ndarray, *, end_fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Guess a weapon's grip: along its longest axis, the end with the thinner cross-section is the handle.

    Returns the centre of that end's slice and the unit axis pointing away from it. A guess: plan 10.3's
    visual QA checks it, and ``prop_from_mesh(grip=...)`` overrides it per weapon.
    """
    points = np.asarray(vertices, dtype=np.float64)
    centre = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - centre, full_matrices=False)
    axis = axes[0]
    t = (points - centre) @ axis
    low, high = float(t.min()), float(t.max())
    span = high - low
    radial = np.linalg.norm((points - centre) - np.outer(t, axis), axis=1)
    near_low, near_high = t <= low + end_fraction * span, t >= high - end_fraction * span
    if radial[near_low].mean() > radial[near_high].mean():
        axis, near_low = -axis, near_high
    return points[near_low].mean(axis=0), axis


def prop_from_mesh(name: str, vertices: np.ndarray, faces: np.ndarray, *, source: str = QUATERNIUS_SOURCE,
                   licence: str = "CC0-1.0", grip: dict | None = None, kind: str = "weapon") -> Prop:
    point, axis = grip_from_shape(vertices)
    if grip:
        point = np.asarray(grip.get("grip_point", point), dtype=np.float64)
        axis = np.asarray(grip.get("grip_axis", axis), dtype=np.float64)
    return Prop(name=name, vertices=np.asarray(vertices, np.float64), faces=np.asarray(faces, np.int64),
                grip_point=point, grip_axis=axis / np.linalg.norm(axis), source=source, licence=licence, kind=kind)


# Weapons the product's own generators made (19 December): the meshes T1 meets on a fused character. Their terms are the
# generators', not a public-domain pack's, so they carry their own licence line.
GENERATED_SOURCE = "forge-generated-props"
GENERATED_LICENCE = "project-generated (concept: Z-Image Turbo; mesh: InstantMesh)"
PACK_SOURCES = {"quaternius": QUATERNIUS_SOURCE, "kaykit-adventurers": KAYKIT_SOURCE, "forge-generated": GENERATED_SOURCE}
PACK_LICENCES = {"forge-generated": GENERATED_LICENCE}


def load_props(folder: Path | str, *, grips: Path | str | None = None) -> list[Prop]:
    """Every ``*.obj`` under ``folder`` (Blender-converted packs), with optional ``grips.json`` overrides.

    A pack's props sit in a subfolder named for it (``PACK_SOURCES``), which gives each prop its source; a prop is named
    ``<pack>/<file stem>``, so two packs' daggers stay apart. OBJs directly in ``folder`` count as Quaternius."""
    overrides = json.loads(Path(grips).read_text(encoding="utf-8")) if grips else {}
    props = []
    for path in sorted(Path(folder).rglob("*.obj")):
        vertices, faces = load_obj(path)
        if len(vertices) >= 4 and len(faces):
            pack = path.parent.name if path.parent != Path(folder) else None
            if pack is not None and pack not in PACK_SOURCES:
                raise ValueError(f"props folder {pack!r} is not a registered pack ({sorted(PACK_SOURCES)})")
            name = f"{pack}/{path.stem}" if pack else path.stem
            props.append(prop_from_mesh(name, vertices, faces, source=PACK_SOURCES.get(pack, QUATERNIUS_SOURCE),
                                        licence=PACK_LICENCES.get(pack, "CC0-1.0"), grip=overrides.get(name),
                                        kind=(overrides.get(name) or {}).get("kind", "weapon")))
    return props


def _box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], dtype=np.int64)
    return v, f


def _prism(radius: float, z0: float, z1: float, *, sides: int = 12, axis: str = "z",
           top_radius: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A closed cylinder (or cone frustum) along ``axis`` from ``z0`` to ``z1``."""
    top = radius if top_radius is None else top_radius
    angles = np.linspace(0.0, 2 * math.pi, sides, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    bottom = np.column_stack([ring * radius, np.full(sides, z0)])
    upper = np.column_stack([ring * max(top, 1e-6), np.full(sides, z1)])
    v = np.vstack([bottom, upper, [[0.0, 0.0, z0], [0.0, 0.0, z1]]])
    f = []
    for k in range(sides):
        n = (k + 1) % sides
        f += [[k, n, sides + n], [k, sides + n, sides + k], [2 * sides, n, k], [2 * sides + 1, sides + k, sides + n]]
    if axis == "y":
        v = v[:, [0, 2, 1]]
        f = [face[::-1] for face in f]
    return v, np.asarray(f, dtype=np.int64)


def _join(*meshes: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    vertices, faces, offset = [], [], 0
    for v, f in meshes:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(vertices), np.vstack(faces)


def procedural_prop(rng: random.Random, height: float, *, length_range_h: tuple[float, float] | None = None,
                    min_thickness_h: float = 0.016) -> Prop:
    """A first-party prop built from primitives (plan 10.2): a blade, a hafted weapon or a shield disc.

    Every prop is built along +Z with its grip centred on the origin, so the grip axis is +Z. Sizes are in
    body heights; nothing is thinner than ``min_thickness_h`` (two voxels of the 0.008 h remesh).
    """
    kind = rng.choice(("blade", "axe", "hammer", "spear", "shield"))
    length = rng.uniform(*(length_range_h or SIZE_H[kind])) * height
    thick = max(rng.uniform(0.016, 0.03), min_thickness_h) * height
    grip_length = 0.1 * height
    grip = _prism(max(0.012 * height, thick / 2), -grip_length / 2, grip_length / 2, sides=10)
    if kind == "blade":
        width = rng.uniform(0.03, 0.07) * height
        guard = _box((-1.6 * width, -thick, grip_length / 2), (1.6 * width, thick, grip_length / 2 + thick))
        blade_start, blade_end = grip_length / 2 + thick, grip_length / 2 + thick + 0.85 * length
        blade = _box((-width / 2, -thick / 2, blade_start), (width / 2, thick / 2, blade_end))
        tip = _prism(width / 2, blade_end, blade_end + 0.15 * length, sides=4, top_radius=0.0)
        mesh = _join(grip, guard, blade, tip)
    elif kind == "shield":
        diameter = rng.uniform(0.25, 0.45) * height
        disc = _prism(diameter / 2, thick, 2 * thick + 0.02 * height, sides=24, axis="y")
        mesh = _join(grip, disc)
    else:
        shaft_radius = max(rng.uniform(0.012, 0.022) * height, min_thickness_h * height / 2)
        shaft = _prism(shaft_radius, -0.2 * length, 0.8 * length, sides=10)
        head_size = rng.uniform(0.06, 0.12) * height
        top = 0.8 * length
        if kind == "spear":
            head = _prism(2.2 * shaft_radius, top, top + head_size * 1.5, sides=8, top_radius=0.0)
        elif kind == "axe":
            head = _box((0.0, -thick / 2, top - head_size), (head_size * 1.2, thick / 2, top))
        else:
            head = _box((-head_size / 2, -head_size / 3, top - head_size / 2), (head_size / 2, head_size / 3, top))
        mesh = _join(shaft, head)
    name = f"procedural-{kind}-{rng.randrange(10**6):06d}"
    return Prop(name=name, vertices=mesh[0], faces=mesh[1], grip_point=np.zeros(3), grip_axis=np.array([0.0, 0.0, 1.0]),
                source=PROCEDURAL_SOURCE, licence="first-party (commercial)", kind=kind)


def scale_prop(prop: Prop, factor: float) -> Prop:
    return Prop(name=prop.name, vertices=prop.vertices * factor, faces=prop.faces, grip_point=prop.grip_point * factor,
                grip_axis=prop.grip_axis, source=prop.source, licence=prop.licence, kind=prop.kind)


# ---------------------------------------------------------------- characters

@dataclass
class Character:
    """A rigged character: mesh, joints with names, parents and dense skin weights (rows sum to 1)."""

    uuid: str
    vertices: np.ndarray
    faces: np.ndarray
    joints: np.ndarray
    joint_names: list[str]
    parents: np.ndarray
    weights: np.ndarray
    licence: str
    source: str = "articulation-xl2"
    semantic: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.semantic:
            for index, name in enumerate(self.joint_names):
                key = placement_name(name)
                if key and key not in self.semantic:
                    self.semantic[key] = index
            if "head" in self.semantic and "neck" not in self.semantic:       # no neck bone: the head's parent
                parent = int(self.parents[self.semantic["head"]])
                self.semantic["neck"] = parent if parent >= 0 else self.semantic["head"]

    def joint(self, name: str) -> np.ndarray:
        return self.joints[self.semantic[name]]

    @property
    def vocab(self) -> np.ndarray:
        return np.array([joint_vocab_index(name) for name in self.joint_names], dtype=np.int64)


_EXPORT_SUFFIX = re.compile(r"(_\d+)+$|_armature$|_cop_rig$|\.\d+$", re.I)
_RIGIFY_SPINE = {4: "neck", 5: "neck", 6: "head"}


def placement_name(name: str) -> str | None:
    """The body part a bone is, for placing a prop and a cape (D4 Source B, 10 December).

    ``normalize_bone_name`` first; then the name without an export suffix ("upper_arm_L_5", "bip_hand_L_Armature"),
    and Rigify's numbered spine (spine.004-.005 neck, spine.006 head). Only placement reads this: record labels keep
    ``joint_vocab_index``, so a statue's labels match its character's Source A record."""
    key = normalize_bone_name(name)
    if key:
        return key
    bare = str(name).split(":")[-1].split("|")[-1]
    rigify = re.match(r"^spine[._](\d{3})", bare, re.I)
    if rigify:
        return _RIGIFY_SPINE.get(int(rigify.group(1)))
    for _ in range(3):
        bare = _EXPORT_SUFFIX.sub("", bare)
    return normalize_bone_name(re.sub(r"^bip_", "", bare, flags=re.I))


def is_mixamo_rig(joint_names: list[str]) -> bool:
    return mixamo_skeleton(joint_names)


def character_from_axl(item: dict, *, licence: str = "research (CC-BY-4.0 annotations; Objaverse-XL per-object mesh terms)",
                       max_vertices: int = 60000) -> Character | None:
    """A :class:`Character` from one Articulation-XL2.0 item, or ``None`` when it cannot hold a prop."""
    names = [str(name) for name in item.get("joint_names", [])]
    vertices = np.asarray(item["vertices"], dtype=np.float64)
    if not names or len(vertices) > max_vertices or is_mixamo_rig(names):
        return None
    shape = tuple(int(value) for value in item["skinning_weights_shape"])
    dense = np.zeros(shape, dtype=np.float64)
    dense[np.asarray(item["skinning_weights_row"]), np.asarray(item["skinning_weights_col"])] = \
        np.asarray(item["skinning_weights_value"])
    if dense.shape[0] != len(vertices):
        return None
    totals = dense.sum(axis=1, keepdims=True)
    dense = np.where(totals > 0, dense / np.where(totals > 0, totals, 1), 0.0)
    joints = np.asarray(item["joints"], dtype=np.float64)
    character = Character(uuid=str(item.get("uuid", "")), vertices=vertices, faces=np.asarray(item["faces"], np.int64),
                          joints=joints, joint_names=names,
                          parents=_parents(len(joints), item["bones"], int(item.get("root_index", 0))),
                          weights=dense, licence=licence)
    return character if all(name in character.semantic for name in REQUIRED_JOINTS) else None


def body_frame(character: Character) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit up, left and back directions read from the joints (rigs differ in their up axis)."""
    hips = (character.joint("thigh_l") + character.joint("thigh_r")) / 2
    up = character.joint("head") - hips
    up /= np.linalg.norm(up)
    left = character.joint("upper_arm_l") - character.joint("upper_arm_r")
    left -= up * float(left @ up)
    left /= np.linalg.norm(left)
    return up, left, np.cross(up, left)  # facing -back: up z, left +x gives back +y (Forge canonical)


def body_height(character: Character) -> float:
    up, _, _ = body_frame(character)
    heights = character.vertices @ up
    return float(heights.max() - heights.min())


# ---------------------------------------------------------------- assembly

@dataclass
class Variant:
    """One assembled character with a prop (and maybe a cape), before fusing, with per-vertex truth."""

    character: Character
    vertices: np.ndarray
    faces: np.ndarray
    part: np.ndarray
    behaviour: np.ndarray
    weights: np.ndarray
    info: dict


def place_in_hand(character: Character, prop: Prop, side: str, *, roll: float = 0.0,
                  palm_offset_h: float = 0.03, tilt: float = 0.0, swing: float = 0.0) -> np.ndarray:
    """Prop vertices moved so the grip sits in the palm, its axis tipped ``tilt`` radians from the hand's bone.

    ``swing`` turns the tip direction around the bone. A fist closes across a shaft, so a natural grip holds it near
    90° to the forearm; with ``tilt`` 0 the prop continues the arm's line (D4 review, 10 December)."""
    hand = character.semantic[f"hand_{side}"]
    children = [i for i, parent in enumerate(character.parents) if parent == hand]
    direction = character.joints[children[0]] - character.joints[hand] if children else np.zeros(3)
    if np.linalg.norm(direction) < 1e-6:
        direction = character.joints[hand] - character.joint(f"lower_arm_{side}")
    direction /= np.linalg.norm(direction)
    socket = character.joints[hand] + direction * palm_offset_h * body_height(character)
    axis = direction
    if tilt:
        helper = np.eye(3)[int(np.argmin(np.abs(direction)))]
        first = np.cross(direction, helper)
        first /= np.linalg.norm(first)
        second = np.cross(direction, first)
        across = math.cos(swing) * first + math.sin(swing) * second
        axis = math.cos(tilt) * direction + math.sin(tilt) * across
    moved, _ = place_prop(prop.vertices, prop.grip_point, prop.grip_axis, socket, axis, roll=roll)
    return moved


def cape_for(character: Character, length_h: float, *, columns: int = 10, thickness_h: float = 0.02,
             gap_h: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A cape hanging from a line across the shoulders, on the body's back surface (plan 10.2).

    The back depth is measured in a band from just above the neck joint to 0.1 h below it, between the
    shoulders, so a large head does not push the cape off the back. With no gap, the remesh welds the
    cape's top to the shoulders: the fused case T1 has to learn.
    """
    up, left, back = body_frame(character)
    height = body_height(character)
    right_shoulder, left_shoulder = character.joint("upper_arm_r"), character.joint("upper_arm_l")
    neck = character.joint("neck")
    line = np.linspace(right_shoulder, left_shoulder, columns + 1)
    line += up * float((neck - line.mean(axis=0)) @ up) * 0.5  # between shoulder and neck height
    half_width = float(np.linalg.norm(left_shoulder - right_shoulder)) / 2
    offsets = character.vertices - neck
    vertical = offsets @ up
    band = (vertical <= 0.02 * height) & (vertical >= -0.10 * height) & (np.abs(offsets @ left) < half_width)
    depth = float(np.percentile(offsets[band] @ back, 95)) if band.sum() >= 10 else 0.05 * height
    line += back * (depth + gap_h * height - float((line.mean(axis=0) - neck) @ back))
    vertices, faces, pins = cloth_panel(line, -up, length_h * height, thickness=thickness_h * height, outward=back)
    return vertices, faces, pins


def _nearest_index(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Index of the nearest ``source`` point for every ``target`` point (scipy when present)."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return transfer_labels(source, target, np.arange(len(source)))
    return cKDTree(source).query(target)[1]


def assemble(character: Character, prop: Prop, *, side: str, roll: float, cape_length_h: float | None,
             palm_offset_h: float = 0.03, cape_thickness_h: float = 0.02, tilt: float = 0.0,
             swing: float = 0.0) -> Variant:
    """Merge body, prop and cape, with part, behaviour and weight truth per vertex."""
    pieces = {"prop": (place_in_hand(character, prop, side, roll=roll, palm_offset_h=palm_offset_h, tilt=tilt,
                                     swing=swing), prop.faces)}
    pins = {}
    cape_columns = 10
    if cape_length_h is not None:
        cv, cf, cp = cape_for(character, cape_length_h, columns=cape_columns, thickness_h=cape_thickness_h)
        pieces["cape"], pins["cape"] = (cv, cf), cp
    merged = merge_parts((character.vertices, character.faces), pieces, pins)
    body_part, body_behaviour = static_behaviour(character.faces, character.weights, character.vocab)
    total, joints = len(merged.vertices), len(character.joints)
    part = np.zeros(total, dtype=np.int64)
    behaviour = np.zeros(total, dtype=np.int64)
    weights = np.zeros((total, joints), dtype=np.float64)
    count = len(character.vertices)
    part[:count], behaviour[:count], weights[:count] = body_part, body_behaviour, character.weights
    prop_mask = merged.part_masks["prop"]
    part[prop_mask], behaviour[prop_mask] = int(body_part.max()) + 1, HELD
    weights[prop_mask, character.semantic[f"hand_{side}"]] = 1.0
    if "cape" in merged.part_masks:
        cape_mask = merged.part_masks["cape"]
        part[cape_mask], behaviour[cape_mask] = int(body_part.max()) + 2, CLOTH
        # cloth_panel orders vertices side, row, column: the first row is the attachment line. Each column
        # takes the weights of the body vertex nearest its attachment point (shoulders and upper back).
        cape_vertices = merged.vertices[cape_mask]
        column = np.arange(len(cape_vertices)) % (cape_columns + 1)
        nearest = _nearest_index(character.vertices, cape_vertices[: cape_columns + 1])
        weights[cape_mask] = character.weights[nearest[column]]
    info = {"prop": prop.name, "prop_source": prop.source, "prop_kind": prop.kind, "prop_licence": prop.licence,
            "hand": side, "roll": float(roll), "tilt_deg": round(math.degrees(tilt), 1), "cape": cape_length_h is not None,
            "cape_length_h": cape_length_h, "palm_offset_h": palm_offset_h}
    return Variant(character=character, vertices=merged.vertices, faces=merged.faces, part=part,
                   behaviour=behaviour, weights=weights, info=info)


# ---------------------------------------------------------------- fusing and records

def fuse_with_blender(vertices: np.ndarray, faces: np.ndarray, *, blender: Path | str, voxel: float = 0.008,
                      timeout: float = 900.0, threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One watertight statue from the merged mesh (``articulation_fuse.py``, voxel remesh, CPU). ``threads`` caps
    Blender's threads, so parallel workers share the CPU beside a GPU run."""
    with tempfile.TemporaryDirectory(prefix="t2mf-fuse-") as tmp:
        rig, out = Path(tmp) / "merged.npz", Path(tmp) / "statue.npz"
        np.savez_compressed(rig, vertices=np.asarray(vertices, np.float64), faces=np.asarray(faces, np.int64))
        command = [str(blender), "--background", "--factory-startup", *(["--threads", str(threads)] if threads else []),
                   "--python", str(ADAPTER), "--",
                   "--rig", str(rig), "--out", str(out), "--voxel", str(voxel)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        if result.returncode != 0 or not out.exists():
            raise RuntimeError(f"fuse failed ({result.returncode}): {result.stderr[-2000:]}")
        with np.load(out, allow_pickle=False) as statue:
            return statue["vertices"].astype(np.float64), statue["faces"].astype(np.int64)


def dense_truth(variant: Variant, *, spacing_h: float = 0.004, max_samples: int = 400_000,
                seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The variant's truth on a dense sample of its surface: points, part, behaviour and weights.

    Labels go onto the statue from the nearest truth point. Low-poly props have vertices only at the ends
    of long faces, so nearest *vertex* transfer gave a long shaft's middle the arm's labels. Samples every
    ``spacing_h`` body heights (half a remesh voxel) fix that. Each sample takes its triangle's part and
    behaviour (a triangle never spans two parts) and barycentric weights.
    """
    vertices, faces = variant.vertices, variant.faces
    triangles = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    spacing = spacing_h * float(np.ptp(vertices, axis=0).max())
    counts = np.ceil(area / max(spacing * spacing, 1e-18)).astype(np.int64)
    if counts.sum() > max_samples:
        counts = np.ceil(counts * max_samples / counts.sum()).astype(np.int64)
    rng = np.random.default_rng(seed)
    chosen = np.repeat(np.arange(len(faces)), counts)
    u, v = rng.random(len(chosen)), rng.random(len(chosen))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    bary = np.stack([1 - u - v, u, v], axis=1)
    corners = faces[chosen]
    points = np.einsum("nk,nkd->nd", bary, vertices[corners])
    weights = np.einsum("nk,nkj->nj", bary, variant.weights[corners])
    first = corners[:, 0]
    return (np.vstack([vertices, points]), np.concatenate([variant.part, variant.part[first]]),
            np.concatenate([variant.behaviour, variant.behaviour[first]]), np.vstack([variant.weights, weights]))


def statue_record(variant: Variant, statue_vertices: np.ndarray, statue_faces: np.ndarray, *, variant_index: int,
                  rng: np.random.Generator, points: int = 32768, spacing_h: float = 0.004) -> dict:
    """A T1 record (``convert_record``'s keys) for a fused statue, with ``fused``, ``variant``, ``parent_uuid``."""
    truth_points, truth_part, truth_behaviour, truth_weights = dense_truth(variant, spacing_h=spacing_h)
    nearest = _nearest_index(truth_points, statue_vertices)
    part, behaviour, weights = truth_part[nearest], truth_behaviour[nearest], truth_weights[nearest]
    sampled, normals, corner = sample_surface(statue_vertices, statue_faces, points, rng)
    low, high = statue_vertices.min(axis=0), statue_vertices.max(axis=0)
    centre, scale = (low + high) / 2, float((high - low).max()) or 1.0
    dense = weights[corner]
    order = np.argsort(-dense, axis=1)[:, :4]
    values = np.take_along_axis(dense, order, axis=1)
    values /= np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    character = variant.character
    joints = (character.joints - centre) / scale
    cloud = (sampled - centre) / scale
    return {"points": cloud.astype(np.float32), "normals": normals.astype(np.float32),
            "part": part[corner].astype(np.int32), "behaviour": behaviour[corner].astype(np.int8),
            "joints": joints.astype(np.float32), "parents": character.parents.astype(np.int16),
            "joint_vocab": character.vocab.astype(np.int16), "weight_index": order.astype(np.int16),
            "weight_value": values.astype(np.float32),
            "uuid": np.array(f"{character.uuid}-fp{variant_index:02d}"), "source": np.array(SOURCE_ID),
            "licence": np.array(f"{character.licence}; prop: {variant.info['prop_licence']}"),
            "fused": np.array(True), "variant": np.array(variant_index), "parent_uuid": np.array(character.uuid),
            "variant_info": np.array(json.dumps(variant.info, sort_keys=True)),
            "joints_inside_fraction": np.array(joints_inside_fraction(cloud, joints))}


@dataclass
class VariantPlan:
    prop: Prop
    side: str
    roll: float
    cape_length_h: float | None
    tilt: float = 0.0
    swing: float = 0.0


def plan_variants(character: Character, props: list[Prop], rng: random.Random, *, count: int = 10,
                  procedural_fraction: float = 0.3, cape_fraction: float = 0.5,
                  length_range_h: tuple[float, float] = (0.3, 1.2)) -> list[VariantPlan]:
    """Ten variants per character (plan 10.2): a prop (30% procedural), a hand, a roll; half with a cape.

    ``props`` must already be the right pool for the character's split: training weapons for train
    characters, held-out weapons for val and test (plan 10.4).
    """
    height = body_height(character)
    plans = []
    for index in range(count):
        if not props or rng.random() < procedural_fraction:
            prop = procedural_prop(rng, height)
        else:
            base = rng.choice(props)
            length = float(np.ptp(base.vertices @ base.grip_axis))
            prop = scale_prop(base, rng.uniform(*SIZE_H.get(base.kind, length_range_h)) * height / max(length, 1e-9))
        plans.append(VariantPlan(prop=prop, side=rng.choice(("l", "r")), roll=rng.uniform(0.0, 2 * math.pi),
                                 cape_length_h=rng.uniform(0.35, 0.6) if index < count * cape_fraction else None,
                                 tilt=math.radians(rng.uniform(*TILT_GRIP_DEG) if rng.random() < GRIP_FRACTION
                                                   else rng.uniform(*TILT_THRUST_DEG)),
                                 swing=rng.uniform(0.0, 2 * math.pi)))
    rng.shuffle(plans)
    return plans


def build_records(character: Character, props: list[Prop], out: Path, *, seed: int, fuse: Callable | None,
                  count: int = 10, points: int = 32768, split: str = "", held_out: bool = False) -> list[dict]:
    """Plan, assemble, fuse and write every variant of one character. ``fuse=None`` skips the remesh (tests)."""
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{seed}:{character.uuid}")
    entries = []
    for index, plan in enumerate(plan_variants(character, props, rng, count=count)):
        variant = assemble(character, plan.prop, side=plan.side, roll=plan.roll, cape_length_h=plan.cape_length_h,
                           tilt=plan.tilt, swing=plan.swing)
        vertices, faces = fuse(variant.vertices, variant.faces) if fuse else (variant.vertices, variant.faces)
        record = statue_record(variant, vertices, faces, variant_index=index,
                               rng=np.random.default_rng(rng.randrange(2**32)), points=points)
        name = f"fp_{character.uuid}_{index:02d}.npz"
        np.savez_compressed(out / name, **record)
        entries.append({"file": name, "parent_uuid": character.uuid, "variant": index, "split": split,
                        "held_out_props": held_out, **variant.info,
                        "rigid_held_points": int((record["behaviour"] == HELD).sum()),
                        "cloth_points": int((record["behaviour"] == CLOTH).sum()),
                        "joints_inside_fraction": float(record["joints_inside_fraction"])})
    return entries


# ---------------------------------------------------------------- command line (the data worker runs this)

def _character_rows(meta_csv: Path) -> dict[str, dict]:
    import csv

    with open(meta_csv, newline="", encoding="utf-8") as handle:
        return {row["uuid"]: row for row in csv.DictReader(handle)}


def main(argv: list[str] | None = None) -> int:
    """Write Source B records for every character listed in a D4 ``splits.json`` (plan 10.2, 10.4).

    Train characters get training weapons; val and test characters get only the held-out weapons
    (``splits.json["held_out_props"]``, or the seeded choice of :func:`held_out_props`). Every split also
    gets procedural props. Characters are refused, and counted, when they are not character-like, when a
    Mixamo name appears in their path or joints (rule 1.1), or when they lack named hands.
    """
    import argparse
    import zlib

    from .anatomy_data import iter_articulation_xl

    parser = argparse.ArgumentParser(description="D4 Source B: synthetic fused props (data-curation-plan 10.2).")
    parser.add_argument("--axl", type=Path, required=True, nargs="+", help="Articulation-XL2.0 .npz files (read streaming)")
    parser.add_argument("--shard", default="0/1", help="i/n: this worker takes the characters whose uuid hashes to i of n")
    parser.add_argument("--meta", type=Path, required=True, help="meta_Articulation_XL_2.0.csv")
    parser.add_argument("--props", type=Path, required=True, help="folder of Blender-converted weapon .obj files")
    parser.add_argument("--grips", type=Path, help="optional grips.json: per weapon grip_point / grip_axis")
    parser.add_argument("--splits", type=Path, required=True, help="D4 splits.json: train/val/test uuid lists")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=10)
    parser.add_argument("--points", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--limit", type=int, help="stop after this many characters (smoke runs)")
    parser.add_argument("--blender-threads", type=int, help="cap Blender's threads (parallel workers)")
    args = parser.parse_args(argv)

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    split_of = {uuid: split for split in ("train", "val", "test") for uuid in splits.get(split, [])}
    # ``source_b``: the characters whose own record passed the joints-inside check (plan 10.3). A character whose
    # skeleton already sits outside its mesh fails on every statue made from it (D4 smoke run, 10 December).
    allowed_b = set(splits["source_b"]) if "source_b" in splits else None
    props = load_props(args.props, grips=args.grips)
    held = set(splits.get("held_out_props") or held_out_props([prop.name for prop in props], seed=args.seed))
    pools = {"train": [p for p in props if p.name not in held], "val": [p for p in props if p.name in held]}
    pools["test"] = pools["val"]
    meta = _character_rows(args.meta)
    shard, shards = (int(part) for part in args.shard.split("/"))

    def fuse(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return fuse_with_blender(vertices, faces, blender=args.blender, threads=args.blender_threads)

    refused: dict[str, int] = {}
    entries: list[dict] = []
    done: set[str] = set()                       # a uuid in two files is built once (plan 10.1, cross-file duplicates)

    def take(item: dict) -> None:
        uuid = str(item.get("uuid", ""))
        if (args.limit and len(done) >= args.limit) or uuid in done or zlib.crc32(uuid.encode()) % shards != shard:
            return
        row = meta.get(uuid, {})
        reason = None
        if uuid not in split_of:
            reason = "not_in_splits"
        elif allowed_b is not None and uuid not in allowed_b:
            reason = "not_in_source_b"
        elif not any(word in row.get("category_label", "") for word in ("character", "humanoid", "anthropomorphic")):
            reason = "not_character"
        elif "mixamo" in row.get("fileIdentifier", "").lower():
            reason = "mixamo_path"
        elif is_mixamo_rig([str(name) for name in item.get("joint_names", [])]):
            reason = "mixamo_rig"
        character = None if reason else character_from_axl(item)
        if reason is None and character is None:
            reason = "missing_joints_or_weights"
        if reason:
            refused[reason] = refused.get(reason, 0) + 1
            return
        split = split_of[uuid]
        done.add(uuid)
        entries.extend(build_records(character, pools[split], args.out, seed=args.seed, fuse=fuse, count=args.variants,
                                     points=args.points, split=split, held_out=split != "train"))

    for path in args.axl:
        iter_articulation_xl(path, take, stream=True)
    index = {"source": SOURCE_ID, "axl": [str(p) for p in args.axl], "shard": args.shard, "characters": len(done),
             "records": entries, "refused": refused, "held_out_props": sorted(held), "props": sorted(p.name for p in props),
             "joints_outside": sum(entry["joints_inside_fraction"] < 0.9 for entry in entries)}
    args.out.mkdir(parents=True, exist_ok=True)
    name = "index.json" if shards == 1 else f"index_{shard:02d}of{shards:02d}.json"
    (args.out / name).write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in index.items() if k != "records"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
