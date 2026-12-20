"""Damaged training copies of a fused statue for T1's paired study (``docs/design/training-experiments.md`` P5.1).

The plan asks for copies with fused handles, missing edges and clothing in contact with the weapon. These are made at
training time from the approved D4 records, on a record's sampled points, so no new dataset is created and the control
arm draws exactly the same records, subsets and rotations. A copy depends only on the draw that asked for it.

Sizes are fractions of the record's largest extent. They are the builder's choice of 19 December, for the reviewer to
confirm:

* ``fused``: within ``WELD_RADIUS`` of the grip, weapon and body points move most of the way to each other, the way a
  coarse remesh closes a fist around a handle. Labels stay.
* ``missing``: ``HOLES`` balls of ``HOLE_RADIUS`` are cut from the weapon away from the grip; the points are replaced by
  copies of other points.
* ``clothed``: a cloth strip of ``STRIP_POINTS`` points runs from the upper body to a point on the weapon; it follows the
  body's weights at its root.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

KINDS = ("clean", "fused", "missing", "clothed")
WELD_RADIUS = 0.06
HOLES, HOLE_RADIUS = 2, (0.02, 0.05)
STRIP_POINTS, STRIP_WIDTH = 220, 0.08
ARRAYS = ("points", "normals", "behaviour", "part", "weight_slot", "weight_value")


def grip_of(points: np.ndarray, held: np.ndarray, body: np.ndarray) -> np.ndarray:
    """The weapon point closest to the body: where the hand holds it."""
    weapon, skin = points[held], points[body]
    distance, _ = cKDTree(skin[:: max(1, len(skin) // 1024)]).query(weapon)     # enough of the body to find the hand
    return weapon[int(np.argmin(distance))]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


def _fuse(item: dict, held: np.ndarray, body: np.ndarray, rng: np.random.Generator) -> None:
    points, normals = item["points"], item["normals"]
    near = ((points - grip_of(points, held, body)) ** 2).sum(-1) < WELD_RADIUS ** 2
    weapon, skin = np.flatnonzero(near & held), np.flatnonzero(near & body)
    if not len(weapon) or not len(skin):
        return
    pull = float(rng.uniform(0.6, 0.95)) / 2                 # each side moves half the way: they meet in the middle
    old_points, old_normals = points.copy(), normals.copy()
    for mine, other in ((weapon, skin), (skin, weapon)):
        partner = other[cKDTree(old_points[other]).query(old_points[mine])[1]]
        points[mine] = old_points[mine] + pull * (old_points[partner] - old_points[mine])
        normals[mine] = _unit(old_normals[mine] + pull * old_normals[partner])


def _cut(item: dict, held: np.ndarray, body: np.ndarray, rng: np.random.Generator) -> None:
    points = item["points"]
    grip = grip_of(points, held, body)
    blade = np.flatnonzero(held & (((points - grip) ** 2).sum(-1) > WELD_RADIUS ** 2))
    if not len(blade):
        return
    gone = np.zeros(len(points), bool)
    for _ in range(HOLES):
        centre = points[rng.choice(blade)]
        gone |= held & (((points - centre) ** 2).sum(-1) < float(rng.uniform(*HOLE_RADIUS)) ** 2)
    gone &= held
    if gone.all() or not gone.any():
        return
    fill = rng.choice(np.flatnonzero(~gone), int(gone.sum()))
    for key in ARRAYS:
        item[key][gone] = item[key][fill]


def _clothe(item: dict, held: np.ndarray, body: np.ndarray, cloth: int, rng: np.random.Generator) -> None:
    points = item["points"]
    skin, weapon = np.flatnonzero(body), np.flatnonzero(held)
    low, high = points[:, 2].min(), points[:, 2].max()                        # D4 is z-up
    upper = skin[points[skin, 2] > low + 0.65 * (high - low)]
    anchor = int(rng.choice(upper if len(upper) else skin))
    target = points[rng.choice(weapon)]
    along = target - points[anchor]
    across = _unit(np.cross(along, np.array([0.0, 0.0, 1.0])))
    if not across.any():
        across = np.array([1.0, 0.0, 0.0])
    free = np.flatnonzero(~held)
    free = free[free != anchor]
    slots = rng.choice(free, min(STRIP_POINTS, len(free)), replace=False)
    u = rng.random(len(slots)).astype(np.float32)                             # 0 at the shoulder, 1 at the weapon
    v = (rng.random(len(slots)) - 0.5).astype(np.float32) * STRIP_WIDTH
    sag = (4 * u * (1 - u) * 0.04)[:, None] * np.array([0.0, 0.0, -1.0])
    points[slots] = points[anchor] + u[:, None] * along + (v * (1 - 0.7 * u))[:, None] * across + sag
    item["normals"][slots] = _unit(np.cross(along, across))
    item["behaviour"][slots] = cloth
    item["part"][slots] = item["part"].max() + 1
    item["weight_slot"][slots] = item["weight_slot"][anchor]
    item["weight_value"][slots] = item["weight_value"][anchor]


ROUGH, TILT_DEG, STRETCH, NORMAL_NOISE = 0.006, 12.0, 0.15, 0.25


def roughen(item: dict, rng: np.random.Generator) -> dict:
    """A copy that looks more like a generator's mesh than a game asset: its surface noisy (up to ``ROUGH`` of its size),
    its proportions stretched by up to ``STRETCH`` per axis, leaning up to ``TILT_DEG`` degrees. Points, normals and
    joints move together; labels stay. Sizes are the builder's choice of 19 December, for review."""
    scale = rng.uniform(1.0 - STRETCH, 1.0 + STRETCH, 3).astype(np.float32)
    a, b = np.radians(rng.uniform(-TILT_DEG, TILT_DEG, 2))
    lean = (np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], np.float32)
            @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]], np.float32))
    noise = float(rng.uniform(0.0, ROUGH))
    out = dict(item)
    out["points"] = (item["points"] * scale) @ lean.T + rng.normal(0.0, noise, item["points"].shape).astype(np.float32)
    out["joints"] = (item["joints"] * scale) @ lean.T
    normals = (item["normals"] / scale) @ lean.T
    normals = _unit(_unit(normals) + rng.normal(0.0, float(rng.uniform(0.0, NORMAL_NOISE)), normals.shape).astype(np.float32))
    out["normals"] = normals.astype(np.float32)
    return out


def damaged(item: dict, kind: str, rng: np.random.Generator, *, held: int, skin: int, cloth: int) -> dict:
    """``item``'s point arrays with one kind of damage (a copy; other entries are shared). A record without a held
    weapon, or ``clean``, comes back unchanged."""
    if kind == "clean":
        return item
    holding, body = item["behaviour"] == held, item["behaviour"] == skin
    if not holding.any() or not body.any():
        return item
    out = {**item, **{key: item[key].copy() for key in ARRAYS}}
    if kind == "fused":
        _fuse(out, holding, body, rng)
    elif kind == "missing":
        _cut(out, holding, body, rng)
    elif kind == "clothed":
        _clothe(out, holding, body, cloth, rng)
    else:
        raise ValueError(f"unknown damage {kind!r}")
    return out
