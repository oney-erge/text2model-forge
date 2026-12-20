"""A two-stride walk. Coordinates in GLB space, Y up and Z forward."""

from __future__ import annotations

import math

import numpy as np

from text2model_forge.articulation.motion import matrix_to_quat


def ramp(a, b, value):
    u = np.clip((value - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def skeleton(f):
    rig = {}

    def add(name, parent, point):
        rig[name] = parent, np.array(point, dtype=float)

    add("hips", None, [0, *f["hip"][1:]])
    add("chest", "hips", [0, f["shoulder"][1] - 0.085, 0])
    add("head", "chest", f["neck"])
    add("cape", "chest", [0, f["shoulder"][1], f["cape_depth"]])
    for side, sign in (("right", -1), ("left", 1)):
        flip = [sign, 1, 1]
        hip, ankle = np.multiply(f["hip"], flip), np.multiply(f["ankle"], flip)
        add("thigh_" + side, "hips", hip)
        add("shin_" + side, "thigh_" + side, (hip + ankle) / 2 + [0, 0, 0.012])
        add("foot_" + side, "shin_" + side, ankle)
        add("arm_" + side, "chest", np.multiply(f["shoulder"], flip))
        add("forearm_" + side, "arm_" + side, f["elbow" if sign < 0 else "other_elbow"])
        add("hand_" + side, "forearm_" + side, f["grip" if sign < 0 else "other_hand"])
    return rig


def weights(points, f, rig):
    """Blend broad body regions continuously, then anchor all surfaces at the grip."""
    x, y, z = points.T
    shoulder, waist, ankle = f["shoulder"][0], f["hip"][1], f["ankle"][1]
    w = np.zeros((len(points), len(rig)), dtype=np.float32)
    slots = {name: i for i, name in enumerate(rig)}

    def layer(name, amount):
        w[:] *= 1 - amount[:, None]
        w[:, slots[name]] += amount

    w[:, slots["hips"]] = 1
    layer("chest", ramp(waist - 0.06, waist + 0.16, y))
    layer(
        "head",
        ramp(f["neck"][1] - 0.095, f["neck"][1] + 0.03, y)
        * ramp(shoulder * 1.29, shoulder * 0.52, abs(x)),
    )
    cape = ramp(f["cape_depth"] + 0.095, f["cape_depth"] - 0.075, z)
    cape *= ramp(waist + 0.27, waist, y) * ramp(ankle + 0.005, ankle + 0.14, y)
    for side, sign in (("right", -1), ("left", 1)):
        leg = ramp(waist + 0.025, waist - 0.14, y)
        width = 0.031 + 0.064 * np.maximum(
            ramp(ankle - 0.015, ankle + 0.105, y), ramp(-0.068, -0.120, z)
        )
        leg *= ramp(-0.012, width, sign * x)
        knee = rig["shin_" + side][1][1]
        shin = ramp(knee + 0.108, knee - 0.095, y)
        foot = ramp(ankle + 0.105, ankle + 0.005, y)
        w[:] *= 1 - leg[:, None]
        w[:, slots["thigh_" + side]] = leg * (1 - shin)
        w[:, slots["shin_" + side]] = leg * shin * (1 - foot)
        w[:, slots["foot_" + side]] = leg * shin * foot
    layer("cape", cape)
    for side, sign in (("right", -1), ("left", 1)):
        elbow, palm = (rig[j + side][1] for j in ("forearm_", "hand_"))
        outer = ramp(0.75 * shoulder, 1.39 * shoulder, x * sign)
        arm = outer * ramp(elbow[1] - 0.27, elbow[1] - 0.11, y) * ramp(-0.083, 0.028, z)
        arm *= ramp(f["shoulder"][1] + 0.16, f["shoulder"][1] + 0.055, y)
        reach = np.linalg.norm(points - palm, axis=1)
        hand = ramp(shoulder * 0.97, shoulder * 0.54, reach)
        if side == "left" and "shield" in f:
            front = np.maximum(
                ramp(0.01, 0.1, z), ramp(0.247, 0.295, x) * ramp(-0.035, 0.025, z)
            )
            shield = ramp(0.16, 0.245, x) * front * ramp(-0.37, -0.26, y)
            hand = np.maximum(hand, shield)
        forearm = ramp(shoulder * 1.35, shoulder * 0.78, reach)
        layer("arm_" + side, arm)
        layer("forearm_" + side, forearm * outer)
        layer("hand_" + side, hand)
    # Taper competing influences at the four-weight limit to avoid a step
    # when adjacent vertices switch their fourth-strongest bone.
    order = np.argsort(-w, axis=1, kind="stable")
    ids = order[:, :4]
    values = np.take_along_axis(w, ids, axis=1)
    threshold = np.take_along_axis(w, order[:, 4:5], axis=1)
    values -= 0.65 * threshold
    normalized = (values / values.sum(axis=1, keepdims=True)).astype("<f4")
    return np.where(normalized > 0, ids, 0).astype("u1"), normalized


def rotation(pitch=0.0, yaw=0.0, roll=0.0):
    a, b, c = np.cos([pitch, yaw, roll])
    x, y, z = np.sin([pitch, yaw, roll])
    return (
        np.array([[b, 0, y], [0, 1, 0], [-y, 0, b]])
        @ np.array([[1, 0, 0], [0, a, -x], [0, x, a]])
        @ np.array([[c, -z, 0], [z, c, 0], [0, 0, 1]])
    )


def stride(u):
    """Linear stance and a lifted return with matching velocities at both contacts."""
    contact = 0.55
    if u <= contact:
        return 1 - 2 * u / contact, 0.0
    t = (u - contact) / (1 - contact)
    ease = t * t * (3 - 2 * t)
    return -1 + 2 * ease + 2 * (1 - contact) / contact * (ease - t), math.sin(
        math.pi * t
    ) ** 2


def pose(u, rig, f):
    wave = math.tau * u
    drive, sway = math.cos(wave), math.sin(wave)
    bob = -0.004 - 0.010 * math.cos(2 * wave)
    rest = {key: point for key, (_, point) in rig.items()}
    world = {}

    def place(key, rot, offset=None):
        parent = rig[key][0]
        if offset is None:
            c, r = world[parent]
            offset = c + r @ (rest[key] - rest[parent])
        world[key] = offset, rot

    place(
        "hips",
        rotation(yaw=0.085 * drive, roll=0.022 * sway),
        rest["hips"] + [-0.016 * sway, bob, 0],
    )
    place("chest", rotation(0.015, -0.078 * drive, -0.023 * sway))
    place("head", rotation(0.009 * math.cos(2 * wave), -0.025 * drive, -0.012 * sway))
    place(
        "cape",
        rotation(
            0.035 + 0.021 * math.sin(2 * wave - 0.9), -0.038 * drive, 0.024 * sway
        ),
    )
    for side, sign in (("right", -1), ("left", 1)):
        reach, lift = stride((u + (0 if sign < 0 else 0.5)) % 1)
        top, shin, foot = (j + side for j in ("thigh_", "shin_", "foot_"))
        ankle = rest[foot] + [sign * 0.003 * lift, f["lift"] * lift, f["step"] * reach]
        hips, r = world["hips"]
        start = hips + r @ (rest[top] - rest["hips"])
        knee = (start + ankle) / 2 + [0, 0, 0.017 + 0.043 * lift]

        def bend(joint, child, above, below):
            diff = below - above
            base = rest[child] - rest[joint]
            return rotation(
                math.atan2(base[2], -base[1]) - math.atan2(diff[2], -diff[1])
            )

        place(top, bend(top, shin, start, knee), start)
        place(shin, bend(shin, foot, knee, ankle), knee)
        place(foot, rotation(0.10 * lift * -reach), ankle)
        move = sign * drive
        place(
            "arm_" + side, rotation(-0.135 * move, -0.052 * drive, sign * 0.012 * sway)
        )
        elbow = "forearm_" + side
        place(elbow, rotation(-0.12 * move, -0.045 * drive))
        palm = "hand_" + side
        pos = rest[palm] + [
            -0.009 * sway,
            0.009 + 0.008 * math.sin(2 * wave + 0.5),
            f["swing"] * move,
        ]
        place(palm, rotation(-0.047 * move, -0.04 * drive, -0.016 * sway), pos)
    return world


def tracks(rig, f, samples=61):
    keys = {key: [] for key in rig}
    for phase in np.linspace(0, 2, samples):
        world = pose(phase, rig, f)
        for name, (p, r) in world.items():
            parent = rig[name][0]
            if parent is not None:
                q, s = world[parent]
                p, r = s.T @ (p - q), s.T @ r
            keys[name].append((p, r))
    return {
        name: (np.array([p for p, _ in values]), matrix_to_quat([r for _, r in values]))
        for name, values in keys.items()
    }
