"""Generate it apart, then assemble (plan §4 E): an animation-ready asset from pieces, not a statue.

1. ``edit_requests`` turns the approved concept and the Behaviour Sheet into image edits for a
   local edit model (Qwen-Image-Edit-2511 in ComfyUI, ``studio_comfy.qwen_image_edit_2511_workflow``):
   the same character in A-pose with empty hands and no loose garments, each prop alone in an
   orthographic view, each garment flat. Each piece then goes through image-to-3D separately.
2. ``cloth_panel`` rebuilds a simple garment (cape, banner, loincloth) procedurally from measured
   width, length and attachment line, as a two-sided slab with a pinned top row.
3. ``place_prop`` puts a separately generated prop into a hand: the grip point onto the socket and
   the grip axis onto the hand's axis. ``close_grip`` curls the fingers until they reach the handle.
4. ``merge_parts`` joins body, props and garments into one mesh with part masks and pin masks for
   ``compose.typed_binding`` and ``compose.animate``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contracts import ArticulationSpec
from .motion import MotionClip, clip_world


@dataclass
class EditRequest:
    role: str               # body_apose | prop:<part_id> | garment:<part_id>
    prompt: str
    negative: str
    part_id: str | None = None


NEGATIVE = ("extra limbs, missing limbs, cropped, cut off, multiple views, text, watermark, background clutter, "
            "changed face, changed colours, changed proportions")


def edit_requests(parts: list[dict], *, subject: str = "the character") -> list[EditRequest]:
    """``parts``: [{part_id, label, behaviour}] from the Behaviour Sheet (or the Typer's proposals)."""
    removed = [p["label"] or p["part_id"] for p in parts if p["behaviour"] not in {"skin", "static"}]
    body = (f"Show {subject} standing in a neutral A-pose, arms 45 degrees from the body, legs apart, hands open and empty, "
            f"facing the camera, full body, plain light grey background. Keep the face, body, armour colours and proportions "
            f"exactly the same.")
    if removed:
        body += f" Remove {', '.join(removed)}; do not invent anything in their place."
    requests = [EditRequest("body_apose", body, NEGATIVE)]
    for p in parts:
        label = p["label"] or p["part_id"]
        if p["behaviour"] in {"rigid_held", "rigid_mounted", "rigid_jointed"}:
            requests.append(EditRequest(f"prop:{p['part_id']}", f"Show only the {label} from this image, alone, centred, "
                                        f"orthographic side view, full length visible, plain light grey background. Keep its "
                                        f"exact shape, colours and materials.", NEGATIVE + ", hands, person", p["part_id"]))
        elif p["behaviour"] in {"cloth", "rod"}:
            requests.append(EditRequest(f"garment:{p['part_id']}", f"Show only the {label} from this image, laid flat and "
                                        f"fully spread, front view, plain light grey background. Keep its exact colours, "
                                        f"pattern and edge shape.", NEGATIVE + ", person, mannequin", p["part_id"]))
    return requests


def edit_workflows(requests: list[EditRequest], source_image: str, *, seed: int = 0) -> dict[str, dict]:
    """ComfyUI graphs (Qwen-Image-Edit-2511) for every request, keyed by role."""
    from ..studio_comfy import qwen_image_edit_2511_workflow

    return {r.role: qwen_image_edit_2511_workflow(prompt=r.prompt, negative_prompt=r.negative, seed=seed + k,
                                                  prefix=f"forge_assembly_{r.role.replace(':', '_')}", source_image=source_image)
            for k, r in enumerate(requests)}


def cloth_panel(attachment: np.ndarray, down: np.ndarray, length: float, *, rows: int = 16, thickness: float = 0.008,
                flare: float = 0.15, outward: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A two-sided cloth slab hanging from a polyline attachment.

    ``attachment`` (K, 3) is the measured attachment line (e.g. across the shoulders behind the neck),
    ``down`` the hang direction, ``flare`` how much wider the hem is than the top. Returns vertices,
    faces and the pin mask (the top row on both sides).
    """
    attachment = np.asarray(attachment, dtype=np.float64)
    down = np.asarray(down, dtype=np.float64) / np.linalg.norm(down)
    columns = len(attachment) - 1
    centre = attachment.mean(axis=0)
    normal = np.cross(attachment[-1] - attachment[0], down)
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    if outward is not None and np.dot(normal, outward) < 0:
        normal = -normal
    vertices, pins = [], []
    for side in (0, 1):
        for r in range(rows + 1):
            t = r / rows
            for c in range(columns + 1):
                spread = centre + (attachment[c] - centre) * (1 + flare * t)
                vertices.append(spread + down * length * t + normal * thickness * side)
                pins.append(r == 0)
    per_side = (rows + 1) * (columns + 1)

    def vid(side: int, r: int, c: int) -> int:
        return side * per_side + r * (columns + 1) + c

    faces = []
    for side in (0, 1):
        for r in range(rows):
            for c in range(columns):
                quad = [[vid(side, r, c), vid(side, r, c + 1), vid(side, r + 1, c)],
                        [vid(side, r, c + 1), vid(side, r + 1, c + 1), vid(side, r + 1, c)]]
                faces += quad if side == 0 else [f[::-1] for f in quad]
    border = [(0, c) for c in range(columns + 1)] + [(r, columns) for r in range(1, rows + 1)] + \
             [(rows, c) for c in range(columns - 1, -1, -1)] + [(r, 0) for r in range(rows - 1, 0, -1)]
    for k in range(len(border)):
        (r0, c0), (r1, c1) = border[k], border[(k + 1) % len(border)]
        a, b, a2, b2 = vid(0, r0, c0), vid(0, r1, c1), vid(1, r0, c0), vid(1, r1, c1)
        faces += [[a, a2, b], [b, a2, b2]]
    return np.asarray(vertices), np.asarray(faces, dtype=np.int64), np.asarray(pins)


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * k @ k
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def place_prop(prop_vertices: np.ndarray, grip_point: np.ndarray, grip_axis: np.ndarray, socket_position: np.ndarray,
               socket_axis: np.ndarray, *, roll: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Move a prop so its grip lands on the socket and its grip axis follows the socket axis.

    Returns the moved vertices and the 4x4 transform applied (for the record).
    """
    rotation = _rotation_between(np.asarray(grip_axis, float), np.asarray(socket_axis, float))
    if roll:
        axis = np.asarray(socket_axis, float) / np.linalg.norm(socket_axis)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rotation = (np.eye(3) + np.sin(roll) * k + (1 - np.cos(roll)) * k @ k) @ rotation
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(socket_position, float) - rotation @ np.asarray(grip_point, float)
    moved = np.asarray(prop_vertices, float) @ rotation.T + transform[:3, 3]
    return moved, transform


def close_grip(spec: ArticulationSpec, finger_chains: list[list[str]], handle_points: np.ndarray, *, max_angle: float = 1.6,
               steps: int = 32, contact: float = 0.01) -> dict[str, float]:
    """Curl each finger chain until its tip comes within ``contact`` of the handle; returns curl per chain."""
    from .ik import curl_fingers

    handle = np.asarray(handle_points, float)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    result = {}
    for chain in finger_chains:
        tip = chain[-1]
        best = 0.0
        for angle in np.linspace(0.0, max_angle, steps):
            clip = curl_fingers(MotionClip.rest(spec, frames=2), spec, chain, float(angle), start_fraction=0.0, end_fraction=0.01)
            position = clip_world(spec, clip)[-1, index[tip], :3, 3]
            best = float(angle)
            if np.linalg.norm(handle - position, axis=1).min() <= contact:
                break
        result[tip] = best
    return result


@dataclass
class Assembled:
    vertices: np.ndarray
    faces: np.ndarray
    part_masks: dict[str, np.ndarray] = field(default_factory=dict)
    pin_masks: dict[str, np.ndarray] = field(default_factory=dict)


def merge_parts(body: tuple[np.ndarray, np.ndarray], pieces: dict[str, tuple[np.ndarray, np.ndarray]],
                pins: dict[str, np.ndarray] | None = None) -> Assembled:
    """Concatenate meshes; each piece becomes a part mask (and a pin mask when given)."""
    vertices = [np.asarray(body[0], float)]
    faces = [np.asarray(body[1], np.int64)]
    offset = len(vertices[0])
    spans: dict[str, tuple[int, int]] = {}
    for part_id, (v, f) in pieces.items():
        vertices.append(np.asarray(v, float))
        faces.append(np.asarray(f, np.int64) + offset)
        spans[part_id] = (offset, offset + len(v))
        offset += len(v)
    total = offset
    masks, pin_masks = {}, {}
    for part_id, (start, stop) in spans.items():
        mask = np.zeros(total, dtype=bool)
        mask[start:stop] = True
        masks[part_id] = mask
        if pins and part_id in pins:
            pin = np.zeros(total, dtype=bool)
            pin[start:stop] = np.asarray(pins[part_id], bool)
            pin_masks[part_id] = pin
    return Assembled(vertices=np.concatenate(vertices), faces=np.concatenate(faces), part_masks=masks, pin_masks=pin_masks)
