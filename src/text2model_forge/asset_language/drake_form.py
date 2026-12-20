"""Dragon anatomy in metres, Y up. Each loft has its own anatomical landmarks."""

from math import cos, pi, sin

import numpy as np

from .flight_rig import rest

X = (1, 0, 0)
Y = (0, 1, 0)


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _curve(keys, subdivisions):
    """Interpolate station centres and both radii with clamped endpoint tangents."""
    a = np.asarray(keys, dtype=float)
    u = np.linspace(0, len(a) - 1, (len(a) - 1) * subdivisions + 1)
    j = np.minimum(u.astype(int), len(a) - 2)
    v = (u - j)[:, None]
    slope = np.gradient(a, axis=0)
    out = a[j] + (a[j + 1] - a[j]) * v**2 * (3 - 2 * v)
    out += v * (1 - v) * ((1 - v) * slope[j] - v * slope[j + 1])
    return u, out


def _skin(t, links):
    if isinstance(links, str):
        return {links: 1.0}
    if isinstance(links, dict):
        return links
    # Knots are expressed in loft station units, independent of tessellation.
    knots, joints = zip(*links)
    p = np.interp(t, knots, np.arange(len(knots)))
    weights = {}
    for i, key in enumerate(joints):
        v = np.maximum(0.0, 1 - np.abs(p - i))
        weights[key] = weights.get(key, 0.0) + v * v * (3 - 2 * v)
    return weights


def _tube(
    add, material, links, keys, sides=12, steps=2, across=X, power=1.0, detail=None
):
    """Loft a closed skin through (x, y, z, half width, half depth) sections."""
    t, sections = _curve(keys, steps)
    centre = sections[:, :3]
    radius = np.maximum(0.0008, sections[:, 3:])
    tangent = _unit(np.gradient(centre, axis=0))
    up = _unit(np.cross(tangent, across))
    right = np.cross(up, tangent)
    theta = np.arange(sides) * (2 * pi / sides)
    ring = np.column_stack((np.cos(theta), np.sin(theta)))
    ring = np.sign(ring) * abs(ring) ** power
    offset = radius[:, None, :] * ring
    if detail is not None:
        offset = offset * detail(t[:, None], theta[None, :])[..., None]
    xyz = (
        centre[:, None]
        + right[:, None] * offset[..., :1]
        + up[:, None] * offset[..., 1:]
    )
    rows = np.arange(len(t) * sides).reshape(-1, sides)
    next_row = np.roll(rows, -1, axis=1)
    a, b, c, d = rows[:-1], next_row[:-1], rows[1:], next_row[1:]
    faces = np.stack([a, b, c, b, d, c], axis=2).reshape(-1, 3)
    caps = []
    for end, index in ((0, rows.size), (-1, rows.size + 1)):
        cap = np.column_stack((rows[end], next_row[end], np.full(sides, index)))
        caps.append(cap[:, ::-1] if end == 0 else cap)
    vertices = np.vstack([xyz.reshape(-1, 3), centre[[0, -1]]])
    weights = _skin(np.r_[t.repeat(sides), t[[0, -1]]], links)
    add(material, vertices, np.vstack([faces, *caps]), weights)
    return centre, tangent, right, up, radius


def _spur(
    add, links, base, sweep, tip, radius, material="plate", across=X, fluted=False
):
    a, b, c = np.asarray([base, sweep, tip], dtype=float)
    steps = 21 if fluted else 6
    t = np.linspace(0, 1, steps)
    path = (
        ((1 - t) ** 2)[:, None] * a
        + (2 * t * (1 - t))[:, None] * b
        + (t * t)[:, None] * c
    )
    r = radius * (1 - t) ** 0.78 + 0.001
    if fluted:
        r *= 1 + 0.06 * np.sin(t * 18 * pi)
    keys = np.column_stack((path, r, r * (0.87 if fluted else 0.62)))
    _tube(
        add,
        material,
        links,
        keys,
        sides=18 if fluted else 7,
        steps=1,
        across=across,
        detail=(lambda _, angle: 1 + 0.067 * np.cos(6 * angle)) if fluted else None,
    )


def _scute(add, material, links, centre, direction, normal, length, width, relief):
    """A ridged teardrop whose leading edge beds into the surrounding skin."""
    normal = _unit(np.asarray(normal, dtype=float))
    side = _unit(np.cross(normal, direction))
    direction = np.cross(side, normal)
    rim = np.array(
        [
            (-0.75, 0),
            (-0.44, -0.84),
            (-0.10, -1),
            (0.57, -0.54),
            (1.13, 0),
            (0.57, 0.54),
            (-0.10, 1),
            (-0.44, 0.84),
        ]
    )
    border = rim[:, :1] * direction * length + rim[:, 1:] * side * width
    ring = centre + border - 0.91 * relief * normal
    crest = centre + border * 0.72 + 0.45 * relief * normal
    vertices = np.vstack(
        (
            ring,
            crest,
            centre + normal * relief + direction * 0.10 * length,
            centre - normal * relief * 2.15,
        )
    )
    i = np.arange(8)
    j = (i + 1) % 8
    faces = np.column_stack(
        (i, j, i + 8, j, j + 8, i + 8, i + 8, j + 8, 16 + 0 * i, j, i, 17 + 0 * i)
    )
    weights = links(vertices) if callable(links) else _skin(0, links)
    add(material, vertices, faces.reshape(-1, 3), weights)


def _throat(add, links, n, centre, tangent, right, up, radius):
    """Serrated belly scales share their vertices through the bend of the neck."""
    count = 17
    arc = np.linspace(-0.83, 0.83, count)
    rows, stations = [], []
    for j in range(19, len(centre) - 10, 2):
        w, h = radius[j]
        length = np.linalg.norm(centre[j + 1] - centre[j - 1]) * 0.5
        radial = np.outer(w * np.sin(arc), right[j]) - np.outer(h * np.cos(arc), up[j])
        edge = np.cos(arc * 1.99)
        for shift, depth in [
            (-0.72, 0.045),
            (-0.63, 0.108),
            (0.33, 0.090),
            (0.85, 0.050),
        ]:
            offset = length * (shift + 0.73 * abs(arc))
            rows.append(
                centre[j]
                + np.outer(offset, tangent[j])
                + radial * (0.961 + (0.064 + depth) * edge[:, None])
            )
            stations.extend((j + offset / length) / n)
    grid = np.arange(len(rows) * count).reshape(-1, count)
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    faces = np.stack((a, b, c, b, d, c), axis=-1).reshape(-1, 3)
    add("belly", np.vstack(rows), faces, _skin(stations, links))


def _trunk(add, joints):
    # One continuous contour from the tail tip, over the pelvis and keel, into the skull.
    sections = [(0.014, 0.805, -5.92, 0.003, 0.003)]
    links = []
    for j in range(8, -1, -1):
        centre = joints[f"tail{j}"]
        width = 0.038 + 0.365 * ((8 - j) / 8) ** 1.42
        sections.append((*centre, width, width * 1.05))
        links.append((8.5 - j, f"tail{j}"))
    sections.extend(
        [
            (0, 1.55, -0.91, 0.482, 0.467),
            (0, 1.56, -0.55, 0.434, 0.424),
            (0, 1.56, -0.13, 0.463, 0.486),
            (0, 1.56, 0.31, 0.550, 0.579),
            (0, 1.57, 0.66, 0.605, 0.677),
            (0, 1.60, 0.96, 0.572, 0.640),
            (0, 1.73, 1.22, 0.445, 0.505),
            (0, 1.94, 1.48, 0.345, 0.374),
            (0, 2.14, 1.66, 0.290, 0.320),
            (0, 2.40, 1.82, 0.256, 0.294),
            (0, 2.59, 1.99, 0.226, 0.268),
            (0, 2.72, 2.19, 0.217, 0.252),
            (0, 2.76, 2.38, 0.203, 0.208),
            (0, 2.76, 2.50, 0.101, 0.096),
        ]
    )
    links += [
        (10.1, "body"),
        (14.6, "body"),
        (15.9, "neck0"),
        (17.7, "neck1"),
        (19.35, "neck2"),
        (21.65, "head"),
    ]
    # The ventral keel and lateral tendons run along the long axis.
    n = 6
    centre, tangent, right, up, radius = _tube(
        add,
        "scales",
        links,
        sections,
        sides=36,
        steps=n,
        detail=lambda t, a: 1 + 0.016 * np.cos(8 * a) + 0.008 * np.sin(15 * a + t),
    )
    _throat(add, links, n, centre, tangent, right, up, radius)
    for i in range(3, len(centre) - 5):
        p, axis, r, d = centre[i], tangent[i], right[i], up[i]
        w, h = radius[i]
        bind = _skin(i / n, links)
        # Alternate broad armour along the vertebrae with two lower rows of spurs.
        spacing = 4 if i < 60 else 5
        if i % spacing == 0:
            height = (0.035 + 0.40 * h) * (1.2 if i > 92 else 1)
            if i > 93:
                height += 0.086
            height *= 1 + 0.23 * sin(i * 0.72) + 0.11 * cos(i * 1.96)
            root = p + d * h
            _spur(
                add,
                bind,
                root - d * 0.14 * h,
                root + d * height * 0.70 - axis * height * 0.08,
                root + d * height - axis * height * (0.88 + 0.21 * cos(i * 4.17)),
                0.022 + w * 0.15,
                "plate",
            )
            _scute(
                add,
                "plate",
                bind,
                root,
                -axis,
                d,
                0.093 + 0.11 * w,
                0.033 + 0.16 * w,
                0.088 * w,
            )
            for sign in (-1, 1):
                direction = 0.80 * d + 0.60 * sign * r
                a = p + 0.80 * d * h + 0.60 * sign * r * w
                _spur(
                    add,
                    bind,
                    a - direction * 0.07 * w,
                    a + direction * 0.30 * height,
                    a + direction * 0.45 * height - axis * 0.74 * height,
                    0.018 + 0.081 * w,
                    "ridge",
                )
        if i % 2 or w < 0.055:
            continue
        step = np.linalg.norm(centre[i + 1] - centre[i - 1])
        for s in (-1, 1):
            for k, angle in enumerate(
                (0.18, 0.44, 0.69, 0.98, 1.26, 1.54, 1.82, 2.08, 2.31)
            ):
                if i < 40 and k % 2:
                    continue
                angle += 0.033 * sin(i * 0.93 + k * 0.9)
                x, y = s * sin(angle), cos(angle)
                at = (
                    p
                    + d * h * y
                    + r * w * x
                    - axis * ((k % 2) * 0.41 + 0.10 * cos(i + k)) * step
                )
                _scute(
                    add,
                    "plate" if k < 3 else "scales",
                    bind,
                    at,
                    -axis - 0.29 * d,
                    d * y + r * x,
                    (0.81 + 0.10 * sin(i + 2 * k)) * step,
                    w * (0.38 if i < 40 else 0.215),
                    (0.054 + 0.012 * cos(i * 1.2 + k)) * w,
                )
    for s in (-1, 1):
        _spur(
            add,
            "tail8",
            (0, 0.79, -5.28),
            (s * 0.115, 0.84, -5.58),
            (s * 0.087, 0.82, -5.84),
            0.045,
        )


def _lens(add, material, origin, facing, across, width, height, depth):
    keys = [
        (*(origin + facing * (travel * depth)), width * r, height * r)
        for travel, r in (
            (-0.6, 0.31),
            (-0.1, 0.95),
            (0.24, 1),
            (0.69, 0.73),
            (0.92, 0.42),
            (1, 0.045),
        )
    ]
    _tube(add, material, "head", keys, across=across, sides=20, steps=1)


def _face(add, s):
    # Layer a cornea, vertical pupil and catchlight inside a deep, tilted orbit.
    origin = np.array([s * 0.279, 2.845, 2.667])
    normal = _unit(np.array([s * 0.81, 0.13, 0.57]))
    across = _unit(np.array([-s * 0.57, -0.22, 0.81]))
    _lens(add, "pupil", origin, normal, across, 0.114, 0.056, 0.032)
    _lens(add, "eye", origin + 0.018 * normal, normal, across, 0.067, 0.036, 0.027)
    _lens(add, "pupil", origin + 0.041 * normal, normal, across, 0.009, 0.031, 0.009)
    _lens(
        add,
        "glint",
        origin + 0.048 * normal + (0.0, 0.008, 0.015),
        normal,
        across,
        0.008,
        0.006,
        0.006,
    )
    _tube(
        add,
        "plate",
        "head",
        [
            (s * 0.190, 2.83, 2.873, 0.016, 0.016),
            (s * 0.236, 2.857, 2.757, 0.049, 0.034),
            (s * 0.302, 2.905, 2.654, 0.064, 0.040),
            (s * 0.350, 2.940, 2.520, 0.071, 0.045),
            (s * 0.399, 2.975, 2.338, 0.035, 0.027),
            (s * 0.451, 3.023, 2.180, 0.002, 0.002),
        ],
        sides=14,
        steps=4,
        power=0.79,
    )
    _tube(
        add,
        "ridge",
        "head",
        [
            (s * 0.220, 2.784, 2.809, 0.008, 0.005),
            (s * 0.278, 2.794, 2.716, 0.021, 0.016),
            (s * 0.323, 2.806, 2.628, 0.022, 0.015),
            (s * 0.365, 2.846, 2.485, 0.014, 0.012),
            (s * 0.389, 2.867, 2.411, 0.002, 0.002),
        ],
    )
    # A raised nasal rim and a recessed oblique opening on each side of the muzzle.
    origin = np.array([s * 0.156, 2.700, 3.221])
    normal = _unit(np.array([s * 0.59, 0.66, 0.46]))
    across = _unit(np.array([-s * 0.55, -0.37, 1.22]))
    _lens(add, "scales", origin, normal, across, 0.099, 0.059, 0.042)
    _lens(add, "pupil", origin + 0.034 * normal, normal, across, 0.061, 0.026, 0.018)
    _tube(
        add,
        "scales",
        "head",
        [
            (s * 0.15, 2.705, 3.310, 0.008, 0.008),
            (s * 0.161, 2.743, 3.256, 0.023, 0.016),
            (s * 0.177, 2.749, 3.204, 0.026, 0.021),
            (s * 0.197, 2.697, 3.095, 0.019, 0.016),
            (s * 0.206, 2.671, 3.040, 0.004, 0.004),
        ],
        steps=4,
    )
    _tube(
        add,
        "plate",
        "head",
        [
            (s * 0.085, 2.713, 3.288, 0.006, 0.008),
            (s * 0.127, 2.728, 3.195, 0.047, 0.029),
            (s * 0.133, 2.759, 3.048, 0.028, 0.027),
            (s * 0.185, 2.838, 2.816, 0.045, 0.026),
            (s * 0.171, 2.972, 2.573, 0.055, 0.040),
            (s * 0.181, 3.013, 2.405, 0.019, 0.020),
        ],
        steps=4,
    )
    # Swept, fluted crown horns with a pronounced hook above the nape.
    _tube(
        add,
        "horn",
        "head",
        [
            (s * 0.180, 2.920, 2.494, 0.108, 0.098),
            (s * 0.239, 2.997, 2.388, 0.123, 0.109),
            (s * 0.292, 3.106, 2.289, 0.102, 0.095),
            (s * 0.354, 3.205, 2.123, 0.080, 0.076),
            (s * 0.430, 3.257, 1.942, 0.066, 0.056),
            (s * 0.506, 3.324, 1.785, 0.041, 0.046),
            (s * 0.543, 3.443, 1.656, 0.019, 0.022),
            (s * 0.547, 3.568, 1.586, 0.001, 0.001),
        ],
        sides=26,
        steps=10,
        detail=lambda t, a: (
            1
            + 0.077 * np.cos(5 * a + 1.3 * t)
            + 0.064 * np.sin(16 * t) / (1 + 0.25 * t)
        ),
    )
    for j in range(4):
        _scute(
            add,
            "plate",
            "head",
            np.array([s * (0.24 + j * 0.021), 2.946 + j * 0.026, 2.467 - 0.038 * j]),
            [s * 0.3, 0.41, -1],
            [s * 0.8, 0.39, 0.32],
            0.120,
            0.091,
            0.034,
        )
    # The temporal and cheek spurs fan out from the masseter.
    for i, (height, end, span, radius) in enumerate(
        (
            (2.890, 3.205, 1.812, 0.087),
            (2.814, 2.966, 1.855, 0.090),
            (2.738, 2.690, 1.942, 0.076),
            (2.665, 2.439, 2.089, 0.056),
        )
    ):
        x = 0.314 - 0.011 * i
        _spur(
            add,
            "head",
            (s * x, height, 2.411),
            (s * 0.545, height + 0.02, 2.198),
            (s * (0.59 - 0.032 * i), end, span),
            radius,
            "horn" if i == 0 else "plate",
            fluted=True,
        )
        _tube(
            add,
            "scales",
            "head",
            [
                (s * (x - 0.091), height - 0.110, 2.747 - i * 0.026, 0.009, 0.005),
                (s * (x + 0.003), height - 0.047, 2.563, 0.060, 0.043),
                (s * (x + 0.029), height, 2.399, 0.077, 0.064),
                (s * (x + 0.092), height + 0.021, 2.302, 0.044, 0.033),
            ],
            power=0.81,
        )
        for k in range(4):
            at = np.array(
                [
                    s * (x + 0.047 + 0.016 * k),
                    height - 0.028 + k * 0.014,
                    2.532 - 0.058 * k,
                ]
            )
            _scute(
                add,
                "plate",
                "head",
                at,
                [s * 0.3, 0.13, -1],
                [s, 0.18, 0.13],
                0.062 + 0.009 * cos(i + k),
                0.045,
                0.016,
            )
    for i in range(12):
        z = 2.79 + i * 0.038
        for j in range(2):
            at = np.array(
                [
                    s * (0.235 - i * 0.0035),
                    2.695 - 0.0036 * i - 0.039 * j,
                    z + 0.013 * j,
                ]
            )
            _scute(
                add,
                "plate" if i < 3 else "scales",
                "head",
                at,
                [0, 0.24, -1],
                [s, 0.07, 0.10],
                0.042,
                0.031 + 0.006 * sin(i * 3),
                0.008,
            )
    # Fleshy gums and the bony outer lip follow separate contours along the jaw.
    _tube(
        add,
        "scales",
        "head",
        [
            (s * 0.264, 2.641, 2.537, 0.025, 0.021),
            (s * 0.226, 2.614, 2.740, 0.038, 0.026),
            (s * 0.202, 2.584, 2.912, 0.026, 0.019),
            (s * 0.190, 2.561, 3.106, 0.033, 0.027),
            (s * 0.160, 2.560, 3.232, 0.041, 0.030),
            (s * 0.065, 2.552, 3.315, 0.032, 0.018),
            (s * 0.003, 2.551, 3.326, 0.028, 0.014),
        ],
        across=Y,
        steps=4,
        detail=lambda t, a: 1 + 0.105 * np.sin(10 * t + 0.54 * a),
    )
    _tube(
        add,
        "scales",
        "head",
        [
            (s * 0.226, 2.575, 2.61, 0.038, 0.023),
            (s * 0.193, 2.512, 2.782, 0.033, 0.026),
            (s * 0.171, 2.443, 2.953, 0.025, 0.022),
            (s * 0.167, 2.397, 3.082, 0.021, 0.021),
            (s * 0.133, 2.382, 3.213, 0.021, 0.025),
            (s * 0.049, 2.385, 3.294, 0.019, 0.018),
            (s * 0.002, 2.388, 3.310, 0.012, 0.011),
        ],
        across=Y,
        steps=4,
    )


def _jaw(add):
    _tube(
        add,
        "scales",
        "head",
        [
            (0, 2.76, 2.082, 0.112, 0.119),
            (0, 2.814, 2.234, 0.273, 0.221),
            (0, 2.811, 2.393, 0.348, 0.261),
            (0, 2.795, 2.536, 0.335, 0.242),
            (0, 2.77, 2.677, 0.282, 0.196),
            (0, 2.720, 2.804, 0.235, 0.154),
            (0, 2.670, 3.065, 0.216, 0.129),
            (0, 2.638, 3.199, 0.203, 0.12),
            (0, 2.627, 3.291, 0.161, 0.103),
            (0, 2.607, 3.338, 0.076, 0.068),
            (0, 2.602, 3.353, 0.021, 0.028),
        ],
        sides=36,
        steps=4,
        power=0.79,
    )
    _tube(
        add,
        "scales",
        "head",
        [
            (0, 2.622, 2.252, 0.134, 0.064),
            (0, 2.588, 2.441, 0.274, 0.146),
            (0, 2.520, 2.658, 0.235, 0.112),
            (0, 2.434, 2.851, 0.196, 0.087),
            (0, 2.360, 3.103, 0.172, 0.063),
            (0, 2.349, 3.217, 0.143, 0.058),
            (0, 2.36, 3.301, 0.077, 0.042),
            (0, 2.36, 3.331, 0.015, 0.017),
        ],
        sides=28,
        steps=4,
        power=0.75,
    )
    # Mouth lining tapers into the corner. The tongue rises above the lower teeth at the throat.
    _tube(
        add,
        "mouth",
        "head",
        [
            (0, 2.603, 2.47, 0.238, 0.080),
            (0, 2.564, 2.663, 0.230, 0.079),
            (0, 2.489, 2.837, 0.176, 0.053),
            (0, 2.422, 3.084, 0.153, 0.031),
            (0, 2.409, 3.213, 0.117, 0.020),
            (0, 2.395, 3.281, 0.058, 0.013),
        ],
        sides=20,
        steps=3,
    )
    _tube(
        add,
        "mouth",
        "head",
        [
            (0, 2.594, 2.617, 0.190, 0.074),
            (0, 2.572, 2.776, 0.203, 0.042),
            (0, 2.555, 2.993, 0.194, 0.041),
            (0, 2.536, 3.194, 0.16, 0.041),
            (0, 2.532, 3.299, 0.061, 0.028),
        ],
        sides=20,
        steps=3,
    )
    for s in (-1, 1):
        _face(add, s)
        _spur(
            add,
            "head",
            (s * 0.032, 2.540, 3.304),
            (s * 0.035, 2.513, 3.329),
            (s * 0.027, 2.446, 3.304),
            0.023,
            "teeth",
        )
        _spur(
            add,
            "head",
            (s * 0.048, 2.391, 3.287),
            (s * 0.046, 2.420, 3.312),
            (s * 0.043, 2.455, 3.278),
            0.016,
            "teeth",
        )
        for k in range(13):
            t = k / 12
            x = s * (0.201 - 0.035 * t - 0.093 * t**8)
            z = 2.752 + 0.539 * t
            y = 2.585 - 0.067 * t
            length = (
                0.050 + 0.040 * t + (0.066 if k in (4, 9) else 0.017 * cos(k * 4 + s))
            )
            _spur(
                add,
                "head",
                (x, y + 0.017, z),
                (x + s * 0.011, y - 0.56 * length, z + 0.005),
                (x - s * 0.014, y - length, z - 0.021),
                0.029 if k in (4, 9) else 0.019,
                "teeth",
            )
            if k < 12:
                y = 2.510 - 0.119 * sin(t * pi * 0.5)
                x *= 0.82
                length = 0.059 + 0.021 * sin(7 * k) + (0.040 if k == 10 else 0)
                _spur(
                    add,
                    "head",
                    (x, y - 0.011, z + 0.020),
                    (x + s * 0.006, y + 0.5 * length, z + 0.021),
                    (x - s * 0.011, y + length, z + 0.007),
                    0.016,
                    "teeth",
                )
        for k in range(6):
            _spur(
                add,
                "head",
                (s * (0.184 - k * 0.014), 2.547 - k * 0.031, 2.53 + 0.102 * k),
                (s * (0.276 - k * 0.017), 2.41 - k * 0.032, 2.464 + 0.108 * k),
                (
                    s * (0.301 - k * 0.02),
                    2.205 + 0.036 * sin(k * 3.9),
                    2.301 + 0.133 * k,
                ),
                0.051 - k * 0.004,
                "plate",
            )
        for j in range(8):
            z = 2.969 - j * 0.085
            h = 2.77 + 0.293 * sin(0.09 + j * 0.210)
            at = np.array([s * (0.049 + j * 0.006), h, z])
            _scute(
                add,
                "plate",
                "head",
                at,
                [0.15 * s, 0.42, -1],
                [s * 0.21, 1, 0.36],
                0.082,
                0.062 + 0.007 * j,
                0.017,
            )
        _tube(
            add,
            "plate",
            "head",
            [
                (s * 0.018, 2.765, 3.08, 0.017, 0.018),
                (s * 0.043, 2.846, 2.86, 0.032, 0.022),
                (s * 0.075, 2.95, 2.69, 0.048, 0.035),
                (s * 0.151, 3.036, 2.499, 0.057, 0.046),
                (s * 0.238, 3.094, 2.271, 0.021, 0.009),
            ],
            steps=4,
        )
    _spur(
        add,
        "head",
        (0, 2.683, 3.156),
        (0, 2.83, 3.156),
        (0, 2.935, 3.021),
        0.066,
        "horn",
    )


def _paw(add, point, joint, s):
    x, _, z = point
    # The flat metacarpal pad and the knuckles contact Y=0 independently.
    _tube(
        add,
        "scales",
        joint,
        [
            (x, 0.105, z - 0.129, 0.071, 0.052),
            (x, 0.105, z - 0.089, 0.132, 0.091),
            (x, 0.105, z, 0.157, 0.105),
            (x, 0.105, z + 0.092, 0.176, 0.105),
            (x, 0.105, z + 0.165, 0.181, 0.081),
            (x, 0.105, z + 0.217, 0.133, 0.042),
        ],
        sides=20,
        steps=1,
        power=0.72,
    )
    for digit in (-1.5, -0.5, 0.5, 1.5):
        reach = 0.329 - 0.049 * abs(digit)
        dx = digit * 0.105
        _tube(
            add,
            "scales",
            joint,
            [
                (x + dx * 0.41, 0.074, z + 0.043, 0.051, 0.039),
                (x + dx * 0.73, 0.074, z + 0.125, 0.074, 0.066),
                (x + dx * 0.80, 0.074, z + 0.165, 0.068, 0.056),
                (x + dx * 0.90, 0.074, z + reach - 0.046, 0.074, 0.054),
                (x + dx, 0.074, z + reach, 0.058, 0.050),
                (x + dx * 1.07, 0.074, z + reach + 0.041, 0.027, 0.034),
            ],
            sides=16,
            steps=1,
            across=Y,
        )
        _tube(
            add,
            "claw",
            joint,
            [
                (x + dx * 0.94, 0.077, z + reach - 0.025, 0.031, 0.030),
                (x + dx, 0.098, z + reach + 0.023, 0.047, 0.045),
                (x + dx * 1.12, 0.086, z + reach + 0.077, 0.037, 0.034),
                (x + dx * 1.24, 0.053, z + reach + 0.12, 0.020, 0.020),
                (x + dx * 1.28, 0.006, z + reach + 0.148, 0.001, 0.001),
            ],
            sides=10,
            steps=2,
        )
        for k in range(3):
            _scute(
                add,
                "plate",
                joint,
                np.array([x + dx * (0.75 + k * 0.09), 0.139, z + 0.137 + k * 0.045]),
                [dx, 0, 1],
                Y,
                0.041,
                0.051,
                0.013,
            )
    _spur(
        add,
        joint,
        (x - s * 0.089, 0.198, z + 0.03),
        (x - s * 0.173, 0.273, z - 0.09),
        (x - s * 0.152, 0.12, z - 0.165),
        0.043,
        "claw",
    )


def _limb(add, joints, s, front):
    suffix = "_l" if s == 1 else "_r"
    names = ("front", "elbow", "wrist") if front else ("rear", "knee", "ankle")
    a, b, c = [j + suffix for j in names]
    # The forearm folds forward from a high elbow. The back hock bends the opposite way.
    if front:
        keys = [
            (s * 0.379, 1.966, 0.752, 0.137, 0.139),
            (s * 0.452, 1.807, 0.940, 0.239, 0.314),
            (*joints[a], 0.261, 0.322),
            (s * 0.548, 1.311, 1.005, 0.226, 0.262),
            (s * 0.590, 1.076, 0.844, 0.171, 0.205),
            (*joints[b], 0.160, 0.183),
            (s * 0.624, 0.728, 0.765, 0.167, 0.165),
            (s * 0.616, 0.565, 0.920, 0.123, 0.121),
            (s * 0.609, 0.362, 1.082, 0.089, 0.083),
            (*joints[c], 0.107, 0.108),
            (s * 0.611, 0.135, 1.213, 0.116, 0.110),
            (s * 0.611, 0.085, 1.222, 0.065, 0.061),
        ]
    else:
        keys = [
            (s * 0.294, 1.946, -1.134, 0.116, 0.144),
            (s * 0.353, 1.793, -1.116, 0.253, 0.337),
            (*joints[a], 0.322, 0.422),
            (s * 0.473, 1.324, -0.904, 0.305, 0.372),
            (s * 0.529, 1.087, -0.682, 0.215, 0.256),
            (*joints[b], 0.185, 0.194),
            (s * 0.549, 0.767, -0.638, 0.175, 0.188),
            (s * 0.553, 0.618, -0.848, 0.144, 0.162),
            (s * 0.556, 0.487, -1.109, 0.111, 0.135),
            (s * 0.55, 0.371, -1.152, 0.089, 0.102),
            (*joints[c], 0.118, 0.117),
            (s * 0.55, 0.135, -1.009, 0.124, 0.124),
            (s * 0.55, 0.088, -0.988, 0.056, 0.050),
        ]
    links = [
        (0, "body"),
        (2.8, a),
        (4.2, a),
        (5.8, b),
        (len(keys) - 3.6, b),
        (len(keys) - 2.3, c),
    ]
    centres, tangents, outer, up, sizes = _tube(
        add,
        "scales",
        links,
        keys,
        sides=22,
        steps=4,
        detail=lambda t, angle: (
            1
            + 0.031 * np.sin(4 * angle + t * 0.32)
            + 0.022 * np.cos(7 * angle - t * 0.24)
        ),
    )

    def follow_limb(points, k):
        # Project each plate onto its parent section. The trailing edge crosses a
        # different skinning weight when the elbow bends in the flight tuck.
        span = np.linalg.norm(centres[k + 1] - centres[k - 1]) * 2
        stations = k / 4 + ((points - centres[k]) @ tangents[k]) / span
        return _skin(stations, links)

    for k in range(4, len(centres) - 6, 2):
        w, h = sizes[k]
        for index in range(9):
            angle = (index - 4) * 0.396 + 0.047 * sin(index + k * 0.57)
            x, y = s * cos(angle), sin(angle)
            normal = outer[k] * x + up[k] * y
            p = (
                centres[k]
                + outer[k] * w * x
                + up[k] * h * y
                + tangents[k] * (index % 2) * 0.021
            )
            p -= 0.026 * w * normal
            _scute(
                add,
                "plate" if index in (3, 4, 5) else "scales",
                lambda v, row=k: follow_limb(v, row),
                p,
                tangents[k] + up[k] * 0.22,
                normal,
                (0.093 if k < 20 else 0.067) * (1 + 0.15 * sin(k + index)),
                w * 0.277,
                w * 0.089,
            )
    if front:
        for j in range(3):
            z = 0.79 + 0.123 * j
            _spur(
                add,
                _skin(1.25, links),
                (s * 0.548, 1.724, z),
                (s * 0.812, 1.852, z - 0.136),
                (s * (0.911 - j * 0.028), 1.973 - j * 0.047, z - 0.314),
                0.086,
                "plate",
            )
        _spur(
            add,
            _skin(5.1, links),
            (s * 0.627, 0.841, 0.660),
            (s * 0.685, 0.938, 0.483),
            (s * 0.690, 0.993, 0.342),
            0.082,
            "horn",
        )
        # Pectoralis and the longitudinal flexor of the lower arm.
        _tube(
            add,
            "scales",
            [(0, "body"), (2, "body"), (4, a)],
            [
                (s * 0.105, 1.265, 1.405, 0.051, 0.079),
                (s * 0.225, 1.412, 1.445, 0.123, 0.136),
                (s * 0.377, 1.537, 1.306, 0.149, 0.158),
                (s * 0.535, 1.436, 1.198, 0.104, 0.108),
                (s * 0.583, 1.231, 1.114, 0.041, 0.050),
            ],
            across=(0, 0, 1),
            steps=4,
            sides=16,
        )
        _tube(
            add,
            "scales",
            [(0, a), (1, b), (3, b), (4, c)],
            [
                (s * 0.675, 0.920, 0.768, 0.046, 0.04),
                (s * 0.701, 0.745, 0.844, 0.089, 0.087),
                (s * 0.683, 0.598, 0.954, 0.064, 0.066),
                (s * 0.654, 0.406, 1.089, 0.033, 0.043),
                (s * 0.639, 0.219, 1.198, 0.024, 0.026),
            ],
            steps=4,
        )
    else:
        _spur(
            add,
            b,
            (s * 0.565, 0.490, -1.121),
            (s * 0.62, 0.557, -1.309),
            (s * 0.601, 0.672, -1.421),
            0.057,
            "claw",
        )
    _paw(add, joints[c], c, s)


def build(add):
    """Emit indexed world-space surfaces and skin weights for the non-wing anatomy."""
    joints = rest()
    _trunk(add, joints)
    _jaw(add)
    for sign in (-1, 1):
        _limb(add, joints, sign, True)
        _limb(add, joints, sign, False)
