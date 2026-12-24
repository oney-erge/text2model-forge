"""Exact segment distances in each sampled pose, independent of joint topology."""
import numpy as np


def _dot(a, b):
    return np.sum(a*b, axis=-1)


def _ratio(n, d):
    return np.divide(n, d, out=np.zeros_like(n), where=d > 0)


def point_distance(p, a, b):
    ab = b-a
    t = _ratio(_dot(p-a, ab), _dot(ab, ab)).clip(0., 1.)
    return np.linalg.norm(p-a-t[..., None]*ab, axis=-1)


def link_distance(a, b, c, d):
    """The minimum lies on the parameter square's boundary or at its stationary point."""
    boundary = np.minimum.reduce([point_distance(a, c, d), point_distance(b, c, d),
                                  point_distance(c, a, b), point_distance(d, a, b)])
    u, v, w = b-a, d-c, c-a
    n = np.cross(u, v)
    den = _dot(n, n)
    s = _ratio(_dot(np.cross(w, v), n), den)
    t = _ratio(_dot(np.cross(w, u), n), den)
    interior = (den > 0) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    residual = np.linalg.norm(u*s[..., None]-v*t[..., None]-w, axis=-1)
    return np.where(interior, np.minimum(boundary, residual), boundary)


def check_clearance(model, xyz_mm):
    rows = []
    for check in model.clearances:
        best = float("inf")
        for left in model.links(check.first):
            for right in model.links(check.second):
                distance = link_distance(*(xyz_mm[x] for x in (*left, *right)))
                frame = int(distance.argmin())
                if distance[frame] < best:
                    best = float(distance[frame])
                    result = dict(first=left, second=right, frame=frame, measured_mm=best,
                                  minimum_mm=check.minimum_mm)
        if best+1.e-7 < check.minimum_mm:
            raise ValueError(f"{check.first} to {check.second}: centerline clearance {best:.3f} mm "
                             f"at frame {result['frame']} needs {check.minimum_mm:g} mm")
        rows.append(result)
    return rows
