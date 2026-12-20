"""Loft a bat-like wing over its arm, wrist, tapered fingers and trailing edge."""

import numpy as np

from .flight_rig import rest


def _tube(add, material, points, weights, radius, sides=10):
    centers = np.asarray(points)
    radius = np.broadcast_to(radius, len(centers))
    tangent = np.gradient(centers, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    x = np.cross(tangent, [0, 1, 0])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(tangent, x)
    t = np.arange(sides) * 2 * np.pi / sides
    rings = centers[:, None] + radius[:, None, None] * (
        x[:, None] * np.cos(t)[:, None] + y[:, None] * np.sin(t)[:, None]
    )
    i = np.arange((len(centers) - 1) * sides)
    j = np.where(i % sides == sides - 1, i + 1 - sides, i + 1)
    faces = np.vstack((np.c_[i, j, j + sides], np.c_[i, j + sides, i + sides]))
    add(
        material,
        rings.reshape(-1, 3),
        faces,
        {k: np.repeat(v, sides) for k, v in weights.items()},
    )


def _panel(add, suffix, s):
    names = ["body"] + [
        n + suffix for n in ("wing", "wing_arm", "wing_hand", "wing_tip")
    ]
    root, elbow, wrist, digit = (rest()[name] for name in names[1:])
    # Leading edge and free tips. The long fan opens from the wrist.
    lead = np.array(
        [root, elbow, wrist, (s * 3.38, 3.0, 1.05), digit, (s * 6.42, 2.58, -0.65)]
    )
    trail = np.array(
        [
            (0.27 * s, 1.70, -1.29),
            (1.30 * s, 1.94, -2.23),
            (2.67 * s, 2.10, -3.01),
            (4.15 * s, 2.22, -2.94),
            (5.54 * s, 2.37, -2.24),
            (6.42 * s, 2.58, -0.65),
        ]
    )
    leading_weights = np.array(
        [
            [0.25, 0.75, 0, 0, 0],
            [0, 0.48, 0.52, 0, 0],
            [0, 0, 0.52, 0.48, 0],
            [0, 0, 0.12, 0.88, 0],
            [0, 0, 0, 0.52, 0.48],
            [0, 0, 0, 0, 1],
        ]
    )
    trailing_weights = np.array(
        [
            [1, 0, 0, 0, 0],
            [0.03, 0.75, 0.22, 0, 0],
            [0, 0.08, 0.36, 0.56, 0],
            [0, 0, 0.14, 0.86, 0],
            [0, 0, 0, 0.36, 0.64],
            [0, 0, 0, 0, 1],
        ]
    )
    nu, nv = 21, 37
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    i = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)).ravel()
    faces = np.vstack((np.c_[i, i + nv, i + 1], np.c_[i + 1, i + nv, i + nv + 1]))
    if s < 0:
        faces = faces[:, ::-1]
    chord = np.sin(np.pi * v)
    for k in range(len(lead) - 1):

        def panel(a, b, index=k):
            p = (1 - v[..., None]) * a[index] + v[..., None] * b[index]
            q = (1 - v[..., None]) * a[index + 1] + v[..., None] * b[index + 1]
            return (1 - u[..., None]) * p + u[..., None] * q

        skin = panel(leading_weights, trailing_weights)
        vec = panel(lead, trail)
        scallop = np.sin(np.pi * u)
        # Catenary-like sag between fingers. Tension creases converge on the leading edge.
        vec[:, :, 2] += scallop * (0.35 * v**3 - 0.10 * (1 - v) ** 3)
        vec[:, :, 1] += scallop * (
            0.085 + 0.17 * chord + 0.017 * np.sin(8 * np.pi * u) * chord
        )
        vec[:, :, 1] += (
            chord * (0.07 + 0.034 * np.sin(2 * np.pi * v)) * (1 - (k + u) / 5)
        )
        if k == 4:
            # Each point at the extreme tip is the same. Taper the surface towards it.
            vec[-1] = vec[-1] * (1 - 1e-4) + vec[-2] * 1e-4
        add(
            "membrane",
            vec.reshape(-1, 3),
            faces,
            {n: skin[:, :, a].ravel() for a, n in enumerate(names)},
        )

        def rib(index, material, radius, offset=0.0, ring=10, points=vec, w=skin):
            _tube(
                add,
                material,
                points[index] + (0, offset, 0),
                {n: w[index][..., a] for a, n in enumerate(names)},
                radius,
                ring,
            )

        widths = [0.18, 0.134, 0.10, 0.072, 0.054, 0.003]
        rib(
            (slice(None), 0),
            "scales",
            np.linspace(widths[k], widths[k + 1], nu),
            ring=16,
        )
        rib((0, slice(None)), "plate", np.linspace(0.073, 0.009, nv))
        rib((slice(None), -1), "ridge", np.linspace(0.014, 0.007, nu), ring=7)
        for q in (4, 9, 14, 17):
            rib((q, slice(1, -1)), "vein", np.linspace(0.009, 0.001, nv - 2), 0.001, 5)
    # A recurved carpal thorn protrudes from the leading edge of each wrist.
    spur = np.array(
        [wrist, (3.03 * s, 3.06, 1.32), (3.13 * s, 3.19, 1.48), (3.26 * s, 3.25, 1.55)]
    )
    _tube(
        add,
        "horn",
        spur,
        {names[2]: np.full(4, 0.52), names[3]: np.full(4, 0.48)},
        [0.105, 0.074, 0.039, 0.002],
    )


def build(add):
    for side, suffix in ((1, "_l"), (-1, "_r")):
        _panel(add, suffix, side)
