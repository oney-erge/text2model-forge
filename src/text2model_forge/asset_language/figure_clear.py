"""Keep arms and weapons out of the body, in every picture of a movement.

A recorded movement belongs to the body that made it. On a wider body, in armour or with a longer blade, its arms go through
the hips and its sword through the leg. Here the movement is asked, picture by picture, how far an arm has to open or a wrist
has to turn until nothing is inside anything, and the cheapest path through all pictures is taken, so that nothing jumps.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from ..articulation.volume_weights import voxelize


class Solid:
    """
    The body at rest as a block of cells, each with its depth under the skin.

    A moved point is asked at rest: it goes back by the same way as the skin next to it. So open sleeves, thin cloth and inner
    walls do not fool it, which a look at the nearest normal does.
    """

    def __init__(self, points: np.ndarray, faces: np.ndarray, cells: int = 170):
        # Shapes from a picture have gaps of a cell or two. With a single closing step two of four figures came out hollow.
        grid = voxelize(points, faces, cells, close=2)
        solid = np.pad(grid["solid"], 1)
        self.size, self.origin = grid["size"], np.asarray(grid["origin"]) - grid["size"]
        self.depth = distance_transform_edt(solid) * self.size
        self.skin, self.points, self.tall = cKDTree(points), points, float(np.ptp(points[:, 1]))

    def under(self, where: np.ndarray, tree: cKDTree, which: np.ndarray, moves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        How deep each place lies under the skin, and which point of `tree` is next to it.

        `tree` holds the moved points `which` of the skin; `moves` is what the joints do to those points, as one matrix a point.
        """
        _, at = tree.query(where, k=3)
        used, at = np.unique(at, return_inverse=True)
        at = at.reshape(len(where), 3)
        back = np.linalg.inv(moves[used, :3, :3])
        shift = moves[used, :3, 3]
        rest = np.einsum("nkij,nkj->nki", back[at], where[:, None] - shift[at])
        cells = ((rest - self.origin) / self.size - 0.5).reshape(-1, 3).T
        deep = map_coordinates(self.depth, cells, order=1, mode="constant").reshape(-1, 3)
        # The air beside a hip is where the arm of the resting body is. That arm is not what the hip is made of: what lies
        # around the place at rest has to be the skin that is next to it now.
        row, column = np.nonzero(deep > 0)
        beside = self.points[self.skin.query(rest[row, column])[1]] - self.points[which[used[at[row, column]]]]
        other = np.linalg.norm(beside, axis=1) > 0.06 * self.tall
        deep[row[other], column[other]] = 0
        return np.median(deep, axis=1), used[at[:, 0]]


def about(axis: np.ndarray, angle: float) -> np.ndarray:
    """A turn around an axis."""
    x, y, z = axis / max(float(np.linalg.norm(axis)), 1e-12)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def path(cost: np.ndarray, places: np.ndarray, change: float) -> np.ndarray:
    """
    The cheapest way through the pictures of a clip.

    `cost` says what each choice costs in each picture (pictures, choices), `places` where the choices lie (choices, any), and
    `change` what it costs to go one unit from one picture to the next, squared.
    """
    step = change * ((places[:, None] - places[None]) ** 2).sum(-1)
    total, came = cost[0].copy(), np.zeros(cost.shape, int)
    for picture in range(1, len(cost)):
        ways = total[None] + step
        came[picture] = ways.argmin(1)
        total = ways.min(1) + cost[picture]
    best = np.zeros(len(cost), int)
    best[-1] = total.argmin()
    for picture in range(len(cost) - 1, 0, -1):
        best[picture - 1] = came[picture, best[picture]]
    return best


class Body:
    """A bound body: points, faces, the weights of its joints, and where the joints are at rest."""

    def __init__(self, points: np.ndarray, faces: np.ndarray, weights: np.ndarray, turns: np.ndarray, places: np.ndarray):
        self.points, self.faces = points, faces
        self.tall, self.ground = float(np.ptp(points[:, 1])), float(points[:, 1].min())
        self.of = np.argsort(-weights, axis=1)[:, :4]
        self.weight = np.take_along_axis(weights, self.of, 1)
        self.weight = self.weight / self.weight.sum(1, keepdims=True)
        self.main = self.of[:, 0]
        self.turns, self.places = turns, places
        self.solid = Solid(points, faces)

    def moves(self, turns: np.ndarray, places: np.ndarray, which: np.ndarray) -> np.ndarray:
        """What one picture does to these points. `turns` and `places` are those of the joints in the world."""
        joint = np.zeros((len(turns), 3, 4))
        joint[:, :, :3] = turns @ self.turns.transpose(0, 2, 1)
        joint[:, :, 3] = places - np.einsum("bij,bj->bi", joint[:, :, :3], self.places)
        return np.einsum("nk,nkij->nij", self.weight[which], joint[self.of[which]])

    def skin(self, moves: np.ndarray, which: np.ndarray) -> np.ndarray:
        return np.einsum("nij,nj->ni", moves[:, :, :3], self.points[which]) + moves[:, :, 3]

    def part(self, joints: Sequence[int], many: int) -> np.ndarray:
        """Points that follow these joints, at most so many, spread over the part."""
        mine = np.flatnonzero(np.isin(self.main, list(joints)))
        return mine[np.unique(np.linspace(0, len(mine) - 1, min(many, len(mine))).astype(int))] if len(mine) else mine


def _some(pictures: int, every: int) -> np.ndarray:
    """Every few pictures, with the first and the last: a turn that is smooth needs no more."""
    return np.unique(np.linspace(0, pictures - 1, max(2, (pictures - 2) // every + 2)).round().astype(int))


def _between(pictures: int, some: np.ndarray, values: np.ndarray) -> np.ndarray:
    values = values.reshape(len(some), -1)
    return np.stack([np.interp(np.arange(pictures), some, column) for column in values.T], 1)


def open_arm(
    body: Body, turns: np.ndarray, places: np.ndarray, *, shoulder: int, arm: Sequence[int], trunk: Sequence[int],
    forward: np.ndarray, outward: float, most: float = 42.0, deep: float = 0.01,
) -> np.ndarray:
    """
    How far an arm opens at the shoulder in each picture, in degrees.

    `turns` and `places` are those of all joints in the world (pictures, joints, ...), `forward` is where the chest looks in each
    picture, `outward` is +1 or -1 for the side on which a turn around it lifts the arm away from the body.
    """
    angles = np.linspace(0, most, 8)
    mine, other = body.part(arm, 120), body.part(trunk, 5000)
    some = _some(len(turns), 3)
    cost = np.zeros((len(some), len(angles)))
    for row, picture in enumerate(some):
        moves = body.moves(turns[picture], places[picture], other)
        tree, pivot = cKDTree(body.skin(moves, other)), places[picture, shoulder]
        points = body.skin(body.moves(turns[picture], places[picture], mine), mine)
        turned = np.concatenate([(points - pivot) @ about(forward[picture], outward * np.radians(a)).T + pivot for a in angles])
        under, _ = body.solid.under(turned, tree, other, moves)
        under = under.reshape(len(angles), -1) / body.tall
        cost[row] = 30 * (under > deep).mean(1) + 100 * under.mean(1) + 0.25 * (angles / most)
    chosen = angles[path(cost, angles[:, None] / most, 2.0)]
    return gaussian_filter1d(_between(len(turns), some, chosen)[:, 0], 2.0, mode="nearest")


def swing_elbow(
    body: Body, turns: np.ndarray, places: np.ndarray, *, shoulder: int, wrist: int, arm: Sequence[int], trunk: Sequence[int],
    outward: float, most: float = 105.0, deep: float = 0.01,
) -> np.ndarray:
    """
    How far the elbow swings around the line from the shoulder to the wrist, in degrees. The hand stays where it is.

    It is for hands that hold something at a fixed place: the arm cannot open there, but it can go around the body.
    """
    angles = np.linspace(-45, most, 11)
    mine, other = body.part(arm, 140), body.part(trunk, 5000)
    some = _some(len(turns), 3)
    cost = np.zeros((len(some), len(angles)))
    for row, picture in enumerate(some):
        moves = body.moves(turns[picture], places[picture], other)
        pivot = places[picture, shoulder]
        axis = places[picture, wrist] - pivot
        points = body.skin(body.moves(turns[picture], places[picture], mine), mine)
        turned = np.concatenate([(points - pivot) @ about(axis, outward * np.radians(a)).T + pivot for a in angles])
        under, _ = body.solid.under(turned, cKDTree(body.skin(moves, other)), other, moves)
        under = under.reshape(len(angles), -1) / body.tall
        cost[row] = 30 * (under > deep).mean(1) + 100 * under.mean(1) + 0.5 * (angles / most) ** 2
    chosen = angles[path(cost, angles[:, None] / 90, 2.0)]
    return gaussian_filter1d(_between(len(turns), some, chosen)[:, 0], 2.0, mode="nearest")


def turn_weapon(
    body: Body, turns: np.ndarray, places: np.ndarray, *, hand: int, weapon: np.ndarray, axes: np.ndarray, not_near: Sequence[int],
    most: float = 60.0, deep: float = 0.01, until: int | None = None, more: np.ndarray | None = None,
) -> np.ndarray:
    """
    How the wrist turns in each picture so that the weapon is in nobody and not under the ground: turns in the frame of the hand.

    `weapon` holds points of the weapon in the frame of the hand, `axes` the two directions across its shaft there. `not_near`
    are the joints of the hand itself. After the picture `until` the weapon is on its own. `more` are points of other things
    (pictures, points, 3) that it must not meet, such as a shield.
    """
    steps = np.array([-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0])
    pairs = np.array([(a, b) for a in steps for b in steps if np.hypot(a, b) <= most + 1e-6])
    vectors = np.radians(pairs) @ axes
    options = np.stack([about(v, np.linalg.norm(v)) if np.linalg.norm(v) > 1e-9 else np.eye(3) for v in vectors])
    other = body.part([j for j in range(len(body.places)) if j not in set(not_near)], 5000)
    end = len(turns) if until is None else max(1, min(until, len(turns)))
    some = _some(end, 3)
    cost = np.zeros((len(some), len(options)))
    for row, picture in enumerate(some):
        moves = body.moves(turns[picture], places[picture], other)
        spots = np.einsum("oij,nj->oni", options, weapon).reshape(-1, 3) @ turns[picture, hand].T + places[picture, hand]
        under, _ = body.solid.under(spots, cKDTree(body.skin(moves, other)), other, moves)
        under = under.reshape(len(options), -1) / body.tall
        low = (body.ground - spots[:, 1].reshape(len(options), -1)) / body.tall
        cost[row] = 40 * (under > deep).mean(1) + 100 * under.mean(1) + 25 * (low > 0.004).mean(1) + 40 * np.maximum(low, 0).mean(1)
        if more is not None and len(more[picture]):
            far = cKDTree(more[picture]).query(spots)[0].reshape(len(options), -1) / body.tall
            cost[row] += 12 * (far < 0.02).mean(1)
    cost += 0.35 * (pairs ** 2).sum(1) / most ** 2
    chosen = _between(len(turns), some, pairs[path(cost, pairs / 20.0, 0.04)])
    smoothed = np.radians(gaussian_filter1d(chosen, 2.0, axis=0, mode="nearest")) @ axes
    return np.stack([about(v, np.linalg.norm(v)) if np.linalg.norm(v) > 1e-9 else np.eye(3) for v in smoothed])


def lay_down(
    body: Body, turns: np.ndarray, places: np.ndarray, weapon: np.ndarray, *, let_go: int, lands: int,
    far: Sequence[float] = (0, 0.12, 0.24, 0.36, 0.5),
) -> tuple[np.ndarray, float]:
    """
    Where a weapon that was let go has to land so that it falls through nobody and nobody lies on it, and what that costs.

    `weapon` are its points in the world in each picture, as it would fall by itself between the pictures `let_go` and `lands`.
    """
    end = len(turns) - 1
    flight = np.linspace(let_go, min(lands, end), 5)[1:]
    pictures = np.unique(np.concatenate([flight, np.linspace(min(lands, end), end, 16)]).round().astype(int))
    options = np.array([(r * np.sin(a), 0.0, r * np.cos(a)) for r in far for a in (np.linspace(0, 2 * np.pi, 12, endpoint=False) if r else [0.0])]) * body.tall
    other, cost = body.part(range(len(body.places)), 5000), np.zeros(len(options))
    for picture in pictures:
        share = np.clip((picture - let_go) / max(1, lands - let_go), 0, 1)
        moves = body.moves(turns[picture], places[picture], other)
        spots = (weapon[picture][None] + options[:, None] * share * share * (3 - 2 * share)).reshape(-1, 3)
        under, _ = body.solid.under(spots, cKDTree(body.skin(moves, other)), other, moves)
        under = under.reshape(len(options), -1) / body.tall
        cost += 40 * (under > 0.008).mean(1) + 100 * under.mean(1)
    cost += 0.6 * np.linalg.norm(options, axis=1) / body.tall
    return options[cost.argmin()], float(cost.min())


def way_round(
    body: Body, turns: np.ndarray, places: np.ndarray, weapon: np.ndarray, *, let_go: int, lands: int, wide: float = 0.1,
) -> np.ndarray:
    """
    Between the hand and the ground a weapon goes around the arm that held it: how far it swings out at the middle of its way.

    `weapon` are its points in the world in each picture. The answer is one direction with a length, to be added with a sine.
    """
    flight = np.unique(np.linspace(let_go, lands, 9)[1:-1].round().astype(int))
    ways = [np.zeros(3)] + [np.array([np.sin(a) * np.cos(u), np.sin(u), np.cos(a) * np.cos(u)]) * r for r in (0.5, 1.0)
                            for u in (0.0, 0.6) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    options = np.array(ways) * wide * body.tall
    other, cost = body.part(range(len(body.places)), 5000), 0.15 * np.linalg.norm(options, axis=1) / (wide * body.tall)
    for picture in flight:
        share = np.sin(np.pi * (picture - let_go) / max(1, lands - let_go))
        moves = body.moves(turns[picture], places[picture], other)
        spots = (weapon[picture][None] + options[:, None] * share).reshape(-1, 3)
        under, _ = body.solid.under(spots, cKDTree(body.skin(moves, other)), other, moves)
        under = under.reshape(len(options), -1) / body.tall
        cost += 40 * (under > 0.008).mean(1) + 100 * under.mean(1)
    return options[cost.argmin()]
