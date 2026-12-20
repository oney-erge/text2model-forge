"""Compile an editable plate-armour program into a self-contained animated GLB."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from math import acos, atan2, ceil, cos, hypot, pi, sin

import numpy as np

from . import armour, warrior
from .armour import ANKLE_Y, CAPE_LENGTH, CAPE_TOP, HIP_Y, LEG
from .kit_mesh import Scene
from .program import Program
from .timing import _unpack_glb

# kind, parent, socket and supported shapes. The names are slots in the kit.
SLOTS = {
    "body": ("skin", None, None, {"plate", "bulwark"}),
    "head": ("skin", "body", "neck", {"beard", "visor", "war_mask"}),
    "helmet": (
        "rigid_mounted",
        "head",
        "crown",
        {"plain", "spiked", "horned", "great_horns"},
    ),
    "pauldrons": ("rigid_mounted", "body", "shoulders", {"ram"}),
    "beard": ("rigid_mounted", "head", "chin", {"braided"}),
    "cape": ("cloth", "body", "shoulders", {"pleated", "flared"}),
    "weapon": (
        "rigid_held",
        "body",
        "hand_right",
        {"sword", "flamberge", "mace", "axe"},
    ),
    "shield": ("rigid_mounted", "body", "forearm_left", {"round", "knotwork"}),
}
STEP = 0.30
SIDES = (("right", -1), ("left", 1))


def _validate(program):
    if program.reference_sha256:
        raise ValueError("this kit cannot reproduce a reference image")
    parts = {p.id: p for p in program.parts}
    if not {"head", "body"} <= parts.keys():
        raise ValueError("requires body and head")
    if "beard" in parts and parts["head"].shape == "beard":
        raise ValueError("the open face already includes a beard")
    for p in program.parts:
        if p.id not in SLOTS or p.box:
            raise ValueError(f"unsupported kit part {p.id}")
        kind, parent, socket, shapes = SLOTS[p.id]
        if (kind, parent, socket) != (
            p.kind,
            p.parent,
            p.socket,
        ) or p.shape not in shapes:
            raise ValueError(f"unsupported shape or attachment for {p.id}")
        if set(p.protect) - ({"left_eye", "right_eye"} if p.id == "head" else set()):
            raise ValueError("cannot locate the protected region")
    for p in program.phases:
        duration = p.seconds / p.rate
        if (
            p.action not in ("walk", "jump", "wait")
            or p.target != "body"
            or not 0.4 <= duration <= 12
        ):
            raise ValueError("supports walk, jump or wait on body for 0.4 to 12 s")
        if p.action == "jump" and not 0.72 <= duration <= 1.25:
            raise ValueError("jump requires 0.72 to 1.25 seconds")
    return parts


def _cape(scene, flared=False):
    # Bind each row between two joints. Rest coordinates and bind matrices are in world space.
    count = 6
    drop = 1.065 if flared else CAPE_LENGTH
    flare = 0.411 if flared else 0.18
    length = drop / count
    parent = "body"
    matrices, joints = [], []
    for i in range(count + 1):
        name = f"mantle_{i}"
        scene.node(
            name,
            "cape",
            parent,
            (0, -length, 0) if i else (0, CAPE_TOP - HIP_Y, -0.211),
        )
        joints.append(scene.ids[name])
        inverse = np.eye(4)
        inverse[:3, 3] = [0, -CAPE_TOP + i * length, 0.211]
        matrices.append(inverse.T.ravel())
        parent = name
    scene.doc["skins"] = [
        {
            "name": "cloth",
            "joints": joints,
            "skeleton": joints[0],
            "inverseBindMatrices": scene.store(matrices, "MAT4"),
        }
    ]
    cape = scene.node("cape", "cape", "body")
    # Skinned geometry has no animated parent transform. The bones supply the motion.
    cid = scene.ids["cape"]
    scene.doc["nodes"][0]["children"].remove(cid)
    scene.doc["scenes"][0]["nodes"].append(cid)
    columns = 32
    for begin, end, mat in [
        (0, 0.91, "cloth"),
        (0.91, 0.955, "cloth_trim"),
        (0.955, 1, "cloth"),
    ]:
        verts, faces = [], []
        rows = max(1, round((end - begin) * 24))
        for j, t in enumerate(np.linspace(begin, end, rows + 1)):
            for i, u in enumerate(np.linspace(-1, 1, columns + 1)):
                v = t * (1 - 0.058 * u * u)
                z = (
                    -0.211
                    - 0.205 * v
                    + 0.048 * u * u
                    + (0.01 + 0.012 * v) * cos(u * 5 * pi)
                )
                verts.append((u * (0.262 + flare * v), CAPE_TOP - v * drop, z))
                if j and i:
                    k = len(verts) - 1
                    faces.extend(
                        [
                            (k - columns - 2, k - columns - 1, k),
                            (k - columns - 2, k, k - 1),
                        ]
                    )
        cape.surface(mat, verts, faces, smooth=True)

    def bind(p):
        row = np.clip((CAPE_TOP - p[:, 1]) / length, 0, count)
        index = np.minimum(row.astype(int), count - 1)
        b = np.round(row - index, 7)
        zero = np.zeros(len(p))
        joints = np.column_stack([index, index + 1, zero, zero])
        weights = np.column_stack([1 - b, b, zero, zero])
        return np.where(weights == 0, 0, joints), weights

    return {"mesh": "cape", "bind": bind}


def _geometry(scene, parts):
    new = scene.node
    torso = new("body", "body", at=(0, HIP_Y, 0))
    armour.torso(torso, "body")
    heavy = parts["body"].shape == "bulwark"
    if heavy:
        warrior.surcoat(torso)
    face = parts["head"].shape
    head = new("head", "head", "body", (0, 0.598, 0.023))
    if face == "war_mask":
        warrior.mask(head)
    else:
        armour.face(head, face, "head")
    for side, s in SIDES:
        eye = new(side + "_eye", "head", "head")
        if face == "war_mask":
            warrior.eye(eye, s)
        else:
            armour.eye(eye, s, face == "visor")
        thigh = new("thigh_" + side, "body", "body", (0.139 * s, 0, 0))
        shin = new("shin_" + side, "body", "thigh_" + side, (0, -LEG, 0))
        foot = new("foot_" + side, "body", "shin_" + side, (0, -LEG, 0))
        armour.legs(thigh, shin, foot, "body")
        if heavy:
            warrior.greaves(shin, foot)
            arm = warrior.shoulder(scene, side, s)
        else:
            arm = new("arm_" + side, "body", "body", (0.38 * s, 0.439, 0))
        elbow = new("forearm_" + side, "body", "arm_" + side, (0, -0.257, 0))
        fist = new("hand_" + side, "body", "forearm_" + side, (0, -0.353, 0))
        armour.arms(arm, elbow, fist, "body", s)
    if "helmet" in parts:
        helmet = new("helmet", "helmet", "head")
        armour.helm(helmet, parts["helmet"].shape, "helmet")
        if parts["helmet"].shape == "great_horns":
            warrior.horns(helmet)
    if "pauldrons" in parts:
        warrior.pauldrons(new("pauldrons", "pauldrons", "body", (0, 0.439, 0)))
    if "beard" in parts:
        warrior.braid(new("beard", "beard", "head", (0, -0.06, 0.14)))
    if "weapon" in parts:
        weapon = new("weapon", "weapon", "hand_right")
        shape = parts["weapon"].shape
        if shape == "axe":
            warrior.axe(weapon)
        else:
            armour.weapon(weapon, shape, "weapon")
        half_angle = 0.356 if shape == "axe" else 0.155
        scene.doc["nodes"][scene.ids["weapon"]]["rotation"] = [
            0,
            0,
            sin(half_angle),
            cos(half_angle),
        ]
    if "shield" in parts:
        # Parent to the forearm, with a fixed grip at its distal end.
        shield = new("shield", "shield", "forearm_left", (0.081, -0.51, 0.088))
        armour.shield(shield, "shield")
        if parts["shield"].shape == "knotwork":
            warrior.knotwork(shield)
        shield.bar(armour.HIDE, (-0.081, -0.102, -0.18), (-0.081, 0.102, -0.18), 0.026)
        for end in (-0.102, 0.102):
            shield.bar(armour.GOLD, (-0.081, end, -0.18), (-0.081, end, 0), 0.018)
        scene.doc["nodes"][scene.ids["shield"]]["rotation"] = [
            sin(0.53),
            0,
            0,
            cos(0.53),
        ]
    return _cape(scene, parts["cape"].shape == "flared") if "cape" in parts else None


def _ease(x):
    return x * x * (3 - 2 * x)


def _pose(action, u, seconds, start, steps, cloth):
    z, lift, tuck, bounce, swing, flap = start, 0.0, 0.0, 0.0, 0.0, 0.0
    feet = {s: [start, 0.0] for _, s in SIDES}
    if action == "walk":
        step = min(steps - 1, int(u * steps))
        t = u * steps - step
        support = start + step * STEP
        moving = -1 if step % 2 == 0 else 1
        a = start + max(0, step - 1) * STEP
        b = start + min(steps - 1, step + 1) * STEP
        feet[-moving] = [support, 0.0]
        feet[moving] = [a + (b - a) * _ease(t), 0.109 * sin(pi * t) ** 2]
        v = step + t - 0.5
        if step == 0:
            v = 0.5 * t * t
        elif step == steps - 1:
            v = steps - 1 - 0.5 * (1 - t) ** 2
        z += STEP * v
        bounce = 0.027 * sin(pi * t) ** 2
        swing = sin(pi * step + pi * t - pi / 2) * min(
            1, 2 * u * steps, 2 * (1 - u) * steps
        )
        flap = 0.12 * sin(pi * u) + 0.026 * sin(2 * pi * u * steps)
    elif action == "jump":
        # Hold both soles down through compression. The flight arc has Earth's gravity.
        f = min(1.0, max(0.0, (u - 0.24) / 0.52))
        lift = 0.5 * 9.81 * (0.52 * seconds) ** 2 * f * (1 - f)
        crouch = (
            sin(pi * u / 0.24) ** 2
            if u < 0.24
            else sin(pi * (1 - u) / 0.24) ** 2
            if u > 0.76
            else 0.0
        )
        tuck = 0.074 * sin(pi * f) ** 2
        bounce = -0.12 * crouch
        flap = 0.27 * sin(pi * f) ** 2 + 0.06 * crouch
        for s in feet:
            feet[s] = [start - 0.07 * sin(pi * f) ** 2, lift + tuck]
    y = HIP_Y + lift + bounce
    pose = {("body", "translation"): [0.0, y, z]}

    def pitch(node, x):
        pose[node, "rotation"] = [sin(x / 2), 0.0, 0.0, cos(x / 2)]

    pitch("head", -0.045 + 0.35 * bounce + 0.18 * lift)
    for side, s in SIDES:
        target, foot_y = feet[s]
        h, reach = y - ANKLE_Y - foot_y, target - z
        ratio = hypot(h, reach) / (2 * LEG)
        if ratio > 1:
            raise ValueError("foot target outside leg reach")
        knee = 2 * acos(ratio)
        hip = -atan2(reach, h) - knee / 2
        pitch("thigh_" + side, hip)
        pitch("shin_" + side, knee)
        pitch("foot_" + side, -hip - knee)
        shoulder = -0.335 + 0.225 * s * swing - 0.57 * lift - 0.38 * bounce
        elbow = -0.725 - 0.04 * s * swing
        pitch("arm_" + side, shoulder)
        pitch("forearm_" + side, elbow)
        pitch("hand_" + side, -0.81 * (shoulder + elbow) + 0.265)
    if cloth:
        for i in range(7):
            pitch(
                f"mantle_{i}",
                (0.295 if i == 0 else -0.033) + flap * (0.28 if i < 3 else 0.10),
            )
    return pose


def _motion(scene, program):
    tracks = defaultdict(list)
    clock, intervals = [], []
    z = start = 0.0
    for p in program.phases:
        duration = p.seconds / p.rate
        steps = max(2, min(16, round(p.seconds * 2)))
        frames = ceil(60 * duration)
        travel = (steps - 1) * STEP if p.action == "walk" else 0.0
        intervals.append(
            {
                "phase": p.id,
                "action": p.action,
                "start_s": start,
                "end_s": start + duration,
                "start_z": z,
                "end_z": z + travel,
                "steps": steps if travel else 0,
            }
        )
        for i in range(1 if clock else 0, frames + 1):
            clock.append(start + duration * i / frames)
            for k, v in _pose(
                p.action, i / frames, duration, z, steps, "cape" in scene.ids
            ).items():
                tracks[k].append(v)
        start += duration
        z += travel
    if not clock:
        for key, value in _pose("wait", 0, 0, 0, 0, "cape" in scene.ids).items():
            scene.doc["nodes"][scene.ids[key[0]]][key[1]] = value
    else:
        for (joint, prop), values in tracks.items():
            scene.doc["nodes"][scene.ids[joint]][prop] = values[0]
        scene.animate(clock, tracks)
        scene.doc["animations"][0]["extras"] = {
            "program_revision": program.revision,
            "motion_phases": [phase.model_dump(mode="json") for phase in program.motion_phases()[0]],
        }
    return intervals


def preview(program: Program):
    program.require_unscored("armour")
    parts = _validate(program)
    scene = Scene(program, armour.palette(parts))
    skin = _geometry(scene, parts)
    scene.meshes(skin)
    intervals = _motion(scene, program)
    data = scene.pack()
    decoded, binary = _unpack_glb(data)
    if decoded != scene.doc or binary != scene.binary:
        raise ValueError("failed to recover character GLB")
    return data, {
        "revision": program.revision,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "status": "unreviewed preview",
        "kit": "armour-v1",
        "parts": dict(scene.bindings),
        "intervals": intervals,
        "clip": program.asset if intervals else None,
        "triangles": sum(
            decoded["accessors"][p["indices"]]["count"] // 3
            for m in decoded["meshes"]
            for p in m["primitives"]
        ),
    }
