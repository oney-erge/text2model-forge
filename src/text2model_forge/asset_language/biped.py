"""Compile an editable plate-armour program into a self-contained animated GLB."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from math import acos, atan2, ceil, cos, hypot, pi, sin

import numpy as np

from . import armour, combat, folk, warrior
from .armour import CAPE_LENGTH, CAPE_TOP
from .folk import BUILDS, PLATE
from .kit_mesh import Scene
from .program import Program
from .timing import _unpack_glb

# Length and extra width at the hem. A half cape ends at the waist.
CAPES = {"pleated": (CAPE_LENGTH, 0.18), "flared": (1.065, 0.411), "half": (0.54, 0.075)}
# kind, parent, socket and supported shapes. The names are slots in the kit.
SLOTS = {
    "body": ("skin", None, None, {"plate", "bulwark", *BUILDS}),
    "head": ("skin", "body", "neck", {"beard", "visor", "war_mask", *folk.HEADS}),
    "helmet": (
        "rigid_mounted",
        "head",
        "crown",
        {"plain", "spiked", "horned", "great_horns", "mohawk"},
    ),
    "pauldrons": ("rigid_mounted", "body", "shoulders", {"ram"}),
    "beard": ("rigid_mounted", "head", "chin", {"braided"}),
    "cape": ("cloth", "body", "shoulders", set(CAPES)),
    "weapon": (
        "rigid_held",
        "body",
        "hand_right",
        {"sword", "flamberge", "mace", "axe", *folk.WEAPONS},
    ),
    "shield": (
        "rigid_mounted",
        "body",
        "forearm_left",
        {"round", "knotwork", *folk.SHIELDS},
    ),
    "offhand": ("rigid_held", "body", "hand_left", {"dagger"}),
    "bow": ("rigid_held", "body", "hand_left", {"recurve"}),
    "quiver": ("rigid_mounted", "body", "back", {"arrows"}),
}
# Combat action, the parts it may target and its shortest and longest phase in seconds.
COMBAT = {
    "idle": ({"body"}, 0.8, 12),
    "run": ({"body"}, 0.8, 12),
    "march": ({"body"}, 0.8, 16),
    "swing": ({"weapon"}, 0.35, 3),
    "shoot": ({"bow"}, 0.5, 4),
    "block": ({"shield", "weapon"}, 0.35, 3),
    "hit": ({"body"}, 0.25, 2),
    "stagger": ({"body"}, 0.6, 4),
    "fall": ({"body"}, 0.6, 4),
}
SIDES = (("right", -1), ("left", 1))


def checked(program):
    """The parts of a figure on two legs, or the reason why this kit cannot build it."""
    program.require_unscored("armour")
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
        if (kind, parent, socket) != (p.kind, p.parent, p.socket):
            raise ValueError(f"unsupported attachment for {p.id}; write: part {p.id} {kind} {parent or '-'} {socket or '-'}")
        if p.shape not in shapes:
            raise ValueError(f"unsupported shape {p.shape} for {p.id}; use {', '.join(sorted(shapes))}")
        if set(p.protect) - ({"left_eye", "right_eye"} if p.id == "head" else set()):
            raise ValueError("cannot locate the protected region")
    left = [i for i in ("shield", "offhand", "bow") if i in parts]
    if len(left) > 1:
        raise ValueError(f"the left arm carries only one of {', '.join(left)}")
    if "quiver" in parts and "bow" not in parts:
        raise ValueError("a quiver needs a bow")
    if parts["body"].shape in BUILDS and "pauldrons" in parts:
        raise ValueError(f"ram pauldrons do not fit a {parts['body'].shape} body")
    if program.stance:
        if program.stance not in combat.STANCES:
            raise ValueError(f"unknown stance {program.stance}; use {', '.join(combat.STANCES)}")
        if "weapon" not in parts:
            raise ValueError("a stance needs a weapon")
        if left and combat.STANCES[program.stance].both:
            raise ValueError(f"the {program.stance} stance needs both hands, but the left one holds the {left[0]}")
    if parts["head"].shape == "hood" and "helmet" in parts:
        raise ValueError("a hood leaves no room for a helmet")
    for i, p in enumerate(program.phases):
        duration = p.seconds / p.rate
        if p.action in COMBAT:
            named = {*combat.STRIKES, *(a.id for a in program.attacks)}
            if p.strike and p.strike not in named:
                raise ValueError(f"unknown strike {p.strike}; use {', '.join(sorted(named))}")
            targets, low, high = COMBAT[p.action]
            if p.action == "swing" and combat.HELD.isdisjoint(parts):
                targets = {"body"}
            if p.target not in targets or not low <= duration <= high:
                raise ValueError(
                    f"{p.action} needs {' or '.join(sorted(targets))} and {low} to {high} s"
                )
            if p.action == "fall" and i + 1 < len(program.phases):
                raise ValueError("fall must be the last phase")
            continue
        if (
            p.action not in ("walk", "jump", "wait")
            or p.target != "body"
            or not 0.4 <= duration <= 12
        ):
            raise ValueError(
                "supports walk, jump or wait on body for 0.4 to 12 s, or a combat action: "
                + ", ".join(COMBAT)
            )
        if p.action == "jump" and not 0.72 <= duration <= 1.25:
            raise ValueError("jump requires 0.72 to 1.25 seconds")
    return parts


def _cape(scene, shape="pleated", build=PLATE):
    # Bind each row between two joints. Rest coordinates and bind matrices are in world space.
    count = 6
    # The cape follows the shoulders. Both scales are exactly one for the plate bodies.
    top = CAPE_TOP
    if build != PLATE:
        top += build.hip + build.shoulder[1] - PLATE.hip - PLATE.shoulder[1]
    wide = build.shoulder[0] / PLATE.shoulder[0]
    drop, flare = CAPES[shape]
    drop *= top / CAPE_TOP
    length = drop / count
    parent = "body"
    matrices, joints = [], []
    for i in range(count + 1):
        name = f"mantle_{i}"
        scene.node(
            name,
            "cape",
            parent,
            (0, -length, 0) if i else (0, top - build.hip, -0.211),
        )
        joints.append(scene.ids[name])
        inverse = np.eye(4)
        inverse[:3, 3] = [0, -top + i * length, 0.211]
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
                verts.append((u * (0.262 + flare * v) * wide, top - v * drop, z))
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
        row = np.clip((top - p[:, 1]) / length, 0, count)
        index = np.minimum(row.astype(int), count - 1)
        b = np.round(row - index, 7)
        zero = np.zeros(len(p))
        joints = np.column_stack([index, index + 1, zero, zero])
        weights = np.column_stack([1 - b, b, zero, zero])
        return np.where(weights == 0, 0, joints), weights

    return {"mesh": "cape", "bind": bind}


def _turn(scene, name, angle, about):
    q = [0, 0, 0, cos(angle / 2)]
    q[about] = sin(angle / 2)
    scene.doc["nodes"][scene.ids[name]]["rotation"] = q


def _size(scene, name, scale):
    if scale != 1:
        scene.doc["nodes"][scene.ids[name]]["scale"] = [scale] * 3


def _geometry(scene, parts):
    new = scene.node
    shape = parts["body"].shape
    build = BUILDS.get(shape, PLATE)
    torso = new("body", "body", at=(0, build.hip, 0))
    heavy = shape == "bulwark"
    if shape in BUILDS:
        folk.torso(torso, shape)
    else:
        armour.torso(torso, "body")
        if heavy:
            warrior.surcoat(torso)
    face = parts["head"].shape
    head = new("head", "head", "body", build.neck)
    _size(scene, "head", build.head)
    if face in folk.HEADS:
        folk.HEADS[face][0](head, "helmet" not in parts)
    elif face == "war_mask":
        warrior.mask(head)
    else:
        armour.face(head, face, "head")
    for side, s in SIDES:
        eye = new(side + "_eye", "head", "head")
        if face in folk.HEADS:
            folk.HEADS[face][1](eye, s)
        elif face == "war_mask":
            warrior.eye(eye, s)
        else:
            armour.eye(eye, s, face == "visor")
        thigh = new("thigh_" + side, "body", "body", (build.hips * s, 0, 0))
        shin = new("shin_" + side, "body", "thigh_" + side, (0, -build.leg, 0))
        foot = new("foot_" + side, "body", "shin_" + side, (0, -build.leg, 0))
        if shape not in BUILDS:
            armour.legs(thigh, shin, foot, "body")
        if heavy:
            warrior.greaves(shin, foot)
            arm = warrior.shoulder(scene, side, s)
        else:
            x, y = build.shoulder
            arm = new("arm_" + side, "body", "body", (x * s, y, 0))
        elbow = new("forearm_" + side, "body", "arm_" + side, (0, -build.upper, 0))
        fist = new("hand_" + side, "body", "forearm_" + side, (0, -build.fore, 0))
        if shape in BUILDS:
            folk.limbs(shape, build, s, thigh, shin, foot, arm, elbow, fist)
        else:
            armour.arms(arm, elbow, fist, "body", s)
    if "helmet" in parts:
        helmet = new("helmet", "helmet", "head")
        if parts["helmet"].shape == "mohawk":
            folk.mohawk(helmet)
        else:
            armour.helm(helmet, parts["helmet"].shape, "helmet")
        if parts["helmet"].shape == "great_horns":
            warrior.horns(helmet)
    if "pauldrons" in parts:
        warrior.pauldrons(new("pauldrons", "pauldrons", "body", (0, 0.439, 0)))
    if "beard" in parts:
        warrior.braid(new("beard", "beard", "head", (0, -0.06, 0.14)))
    if "weapon" in parts:
        weapon = new("weapon", "weapon", "hand_right")
        held = parts["weapon"].shape
        if held in folk.WEAPONS:
            folk.WEAPONS[held](weapon)
        elif held == "axe":
            warrior.axe(weapon)
        else:
            armour.weapon(weapon, held, "weapon")
        _turn(scene, "weapon", 2 * (0.356 if held == "axe" else 0.155), 2)
        _size(scene, "weapon", build.gear)
    if "offhand" in parts:
        folk.dagger(new("offhand", "offhand", "hand_left"))
        _turn(scene, "offhand", -0.31, 2)
        _size(scene, "offhand", build.gear)
    if "bow" in parts:
        folk.bow(new("bow", "bow", "hand_left"))
        for name in ("string_upper", "string_lower"):
            # A unit length of string, stretched by the action between the limb tip and the nock.
            y, z = folk.BOW_TIP
            string = new(name, "bow", "bow", (0, y if name == "string_upper" else -y, z))
            string.bar("ivory", (0, 0, 0), (0, 1, 0), 0.006, sides=5)
        folk.arrow(new("arrow", "bow", "bow", (0, 0, folk.BOW_TIP[1])))
        _size(scene, "bow", build.gear)
    if "quiver" in parts:
        folk.quiver(new("quiver", "quiver", "body"))
    if "shield" in parts:
        # Parent to the forearm, with a fixed grip at its distal end.
        held, size = parts["shield"].shape, build.gear
        at = (0.081, -0.51, 0.088)
        if build != PLATE:
            at = (0.081 * size, -build.fore - 0.157 * size, 0.088 * size)
        shield = new("shield", "shield", "forearm_left", at)
        if held in folk.SHIELDS:
            folk.SHIELDS[held](shield)
        else:
            armour.shield(shield, "shield")
        if held == "knotwork":
            warrior.knotwork(shield)
        shield.bar(armour.HIDE, (-0.081, -0.102, -0.18), (-0.081, 0.102, -0.18), 0.026)
        for end in (-0.102, 0.102):
            shield.bar(armour.GOLD, (-0.081, end, -0.18), (-0.081, end, 0), 0.018)
        _turn(scene, "shield", 1.06, 0)
        _size(scene, "shield", size)
    return _cape(scene, parts["cape"].shape, build) if "cape" in parts else None


def _ease(x):
    return x * x * (3 - 2 * x)


def _pose(action, u, seconds, start, steps, cloth, build=PLATE):
    leg, stride = build.leg, build.step
    z, lift, tuck, bounce, swing, flap = start, 0.0, 0.0, 0.0, 0.0, 0.0
    feet = {s: [start, 0.0] for _, s in SIDES}
    if action == "walk":
        step = min(steps - 1, int(u * steps))
        t = u * steps - step
        support = start + step * stride
        moving = -1 if step % 2 == 0 else 1
        a = start + max(0, step - 1) * stride
        b = start + min(steps - 1, step + 1) * stride
        feet[-moving] = [support, 0.0]
        feet[moving] = [a + (b - a) * _ease(t), 0.109 * sin(pi * t) ** 2]
        v = step + t - 0.5
        if step == 0:
            v = 0.5 * t * t
        elif step == steps - 1:
            v = steps - 1 - 0.5 * (1 - t) ** 2
        z += stride * v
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
    y = build.hip + lift + bounce
    # A body that stands with nearly straight legs sinks into a long step. The kit's own bodies have the slack already.
    y = min(y, *(build.ankle + up + (max(0.0, (1.998 * leg) ** 2 - (at - z) ** 2)) ** 0.5 for at, up in feet.values()))
    pose = {("body", "translation"): [0.0, y, z]}

    def pitch(node, x):
        pose[node, "rotation"] = [sin(x / 2), 0.0, 0.0, cos(x / 2)]

    pitch("head", -0.045 + 0.35 * bounce + 0.18 * lift)
    for side, s in SIDES:
        target, foot_y = feet[s]
        h, reach = y - build.ankle - foot_y, target - z
        ratio = hypot(h, reach) / (2 * leg)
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


def _motion(scene, program, build=PLATE, settle=lambda pose: pose, follow=None):
    """The clip of a body on two legs. `settle` may adjust each pose to the body that carries it, and `follow` sees them all
    and adds what moves because the body does."""
    cloth = "cape" in scene.ids
    if program.temper:
        build = replace(build, lean=build.lean + 0.34 * program.temper.crouch, sway=build.sway + 0.04 * max(program.temper.weight, 0))
    # The solver is only needed for the combat actions and for bodies with a posture of their own.
    fighting = build != PLATE or program.temper or program.stance or program.carriage or "bow" in scene.ids or any(p.action in COMBAT for p in program.phases)
    actor = None
    if fighting:
        actor = combat.Actor(scene, build, _pose("wait", 0, 0, 0, 0, cloth, build), program.temper)
        actor.shapes = {p.id: p.shape for p in program.parts}
        actor.carriage = program.carriage
        actor.learn(program.attacks)
        if program.stance:
            actor.carry(program.stance)

    def frame(action, u, seconds, start, steps, strike=None):
        if action in COMBAT:
            return combat.pose(actor, action, u, seconds, start, steps, strike)
        pose = _pose(action, u, seconds, start, steps, cloth, build)
        if actor:
            roll = 0.0
            if action == "walk":
                # Weight rolls over the planted foot, starting and ending upright.
                roll = build.sway * sin(pi * u * steps) * min(1, 2 * u * steps, 2 * (1 - u) * steps)
            combat.posture(actor, pose, start, roll)
            # A weapon in a stance and a bow stay as they are held. Other arms swing.
            still = ("right", "left") if actor.stance else ("left",) if "bow" in scene.ids else ()
            pose.update({k: v for k, v in actor.rest.items() if k[0].startswith(("arm_", "forearm_", "hand_")) and k[0].endswith(still)})
            if "bow" in scene.ids:
                combat._string(pose, actor, folk.BOW_TIP[1], True)
        return pose

    def paced(p, start, duration):
        steps = max(2, min(16, round(p.seconds * 2)))
        travel = (steps - 1) * build.step if p.action == "walk" else 0.0
        extra = {}
        if p.action in combat.STRIDES:
            # Shorter legs turn over faster.
            steps = max(2, round(p.seconds * combat.gait(actor, p.action).cycles * (PLATE.leg / build.leg) ** 0.5))
            travel = combat.travel(actor, 1.0, steps, p.action)
            extra = {"cycles": steps}
        elif p.action in COMBAT and p.action != "idle":
            extra = {"contact_s": start + duration * actor.contact[combat.score(actor, p.action, p.strike)]}
            if p.action in ("swing", "shoot"):
                extra["strike"] = combat.score(actor, p.action, p.strike)
                if p.action == "swing":
                    extra["goes_back_s"] = start + duration * combat.goes_back(actor, extra["strike"])
                if extra["strike"] in combat.THROWN | {"sling"}:
                    detach = extra["strike"] in combat.THROWN
                    extra["release"] = {"part": p.target, "origin": "grip" if detach else "tip", "detach": detach,
                                        **({"back_s": start + duration * combat.TAKEN} if detach else {})}
        return steps, travel, extra

    return record(scene, program, frame, paced, settle, follow)


def record(scene, program, frame, paced, settle=lambda pose: pose, follow=None):
    """Sample every phase at 60 Hz and write one clip, for a body on any number of legs.

    `frame` gives the pose of an action at one moment. `paced` says how many steps or cycles a phase takes, how far it
    travels and what else is known about it, such as the moment a blow lands."""
    clock, intervals, poses = [], [], []
    z = start = 0.0
    for p in program.phases:
        duration = p.seconds / p.rate
        frames = ceil(60 * duration)
        steps, travel, extra = paced(p, start, duration)
        intervals.append(
            {
                "phase": p.id,
                "action": p.action,
                "start_s": start,
                "end_s": start + duration,
                "start_z": z,
                "end_z": z + travel,
                "steps": steps if travel and p.action == "walk" else 0,
                **extra,
            }
        )
        for i in range(1 if clock else 0, frames + 1):
            clock.append(start + duration * i / frames)
            poses.append(settle(frame(p.action, i / frames, duration, z, steps, p.strike)))
        start += duration
        z += travel
    if not clock:
        still = settle(frame("wait", 0, 0, 0, 0))
        if follow:
            (still,) = follow([still], [{"phase": "wait", "start_s": 0.0, "end_s": 0.0, "start_z": 0.0, "end_z": 0.0}], [0.0])
        for (joint, prop), value in still.items():
            scene.doc["nodes"][scene.ids[joint]][prop] = [float(v) for v in value]
    else:
        if follow:
            poses = follow(poses, intervals, clock)
        # A joint moved by one action holds its rest value during the others.
        idle = {"rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]}
        tracks = {}
        for joint, prop in dict.fromkeys(k for pose in poses for k in pose):
            rest = scene.doc["nodes"][scene.ids[joint]].get(prop, idle.get(prop))
            tracks[joint, prop] = [pose.get((joint, prop), rest) for pose in poses]
        for (joint, prop), values in tracks.items():
            scene.doc["nodes"][scene.ids[joint]][prop] = [float(v) for v in values[0]]
        scene.animate(clock, tracks)
        scene.doc["animations"][0]["extras"] = {
            "program_revision": program.revision,
            "motion_phases": [phase.model_dump(mode="json") for phase in program.motion_phases()[0]],
        }
    return intervals


def preview(program: Program):
    parts = checked(program)
    scene = Scene(program, armour.palette(parts))
    skin = _geometry(scene, parts)
    scene.meshes(skin)
    intervals = _motion(scene, program, BUILDS.get(parts["body"].shape, PLATE))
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
