"""A height map from the squares of a survey, and maps that say what one finds where.

`height.png` has 16 bits. Black is the lowest point and white the highest, and `scan.json` says how many metres each is
above the sea. North is up. The first and the last point of a row lie exactly the side of the land apart, as engines want it.

The maps beside it have 8 bits and the same size: how much of a place is `rock` too steep to hold anything, `loose` stones
under it, `wet` ground, `water`, a `hollow` or a `ridge`. An engine mixes its grounds with them.

A survey from the air sees the surface of a lake and not its bed. So the bed is made here, and `waters.json` says where the
surface was: every river as a line with its width, every lake with its shore. Positions are metres from the middle of the
land, to the east and to the north.

With `squares` the land also comes as models, for an engine that has no other way to take it from a script. All of them have
one origin: the middle of the land at the height of the sea. Put at one place they fit together, with the water in them.

`strewn.json` says where the trees and the stones are that a program strews on its land, with the ground under each of them.
The map `shade` says how much of a place lies under them. What a program wants only `near` the eye stands there as a rule.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

from ..settings import ResolvedSettings
from .gltf_parts import store
from .program import Strewn
from .timing import _pack_glb

SIGNS = ("rock", "loose", "wet", "water", "hollow", "ridge")


def _band(values, low, high):
    """0 below, 1 above, and an even way between."""
    return np.clip((values - low) / (high - low), 0, 1)


def _survey(files: list[Path], west: float, south: float, east: float, north: float) -> tuple[np.ndarray, float, float, float]:
    """The heights inside these limits from squares of one survey, with the metres between two of them and the north-west corner."""
    whole = None
    for file in files:
        with Image.open(file) as image:
            step, (_, _, _, left, top, _) = float(image.tag_v2[33550][0]), image.tag_v2[33922]
            if whole is None:
                spacing, x0, y0 = step, math.floor(west / step) * step - 4 * step, math.ceil(north / step) * step + 4 * step
                whole = np.full((round((y0 - south) / step) + 5, round((east - x0) / step) + 5), np.nan, np.float32)
            if step != spacing:
                raise ValueError(f"{file.name} has a height every {step} metres and the others every {spacing}")
            heights = np.asarray(image, np.float32)
        across, down = round((left - x0) / step), round((y0 - top) / step)
        rows, columns = slice(max(down, 0), min(down + heights.shape[0], whole.shape[0])), slice(max(across, 0), min(across + heights.shape[1], whole.shape[1]))
        if rows.start < rows.stop and columns.start < columns.stop:
            part = heights[rows.start - down:rows.stop - down, columns.start - across:columns.stop - across]
            whole[rows, columns] = np.where(part > -500, part, np.nan)
    return whole, spacing, x0, y0


def heights(files: list[Path], centre, side: float, points) -> np.ndarray:
    """A square of the survey around its centre, north up, with as many points along a side as the engine sizes allow that lie nearest to its own."""
    east, north = centre
    margin = side / 1000
    whole, spacing, x0, y0 = _survey(files, east - side / 2 - margin, north - side / 2 - margin, east + side / 2 + margin, north + side / 2 + margin)
    count = min(points, key=lambda n: abs(math.log(n * spacing / side)))
    step = side / (count - 1)
    left, top = (east - side / 2 - step / 2 - x0) / spacing, (y0 - north - side / 2 - step / 2) / spacing
    box = [max(left, 0), max(top, 0), min(left + count * step / spacing, whole.shape[1]), min(top + count * step / spacing, whole.shape[0])]
    if np.isnan(whole[int(box[1]):math.ceil(box[3]), int(box[0]):math.ceil(box[2])]).any():
        raise ValueError("the survey has holes in this land. Move the place, or take less")
    whole = np.nan_to_num(whole, copy=False)
    return np.asarray(Image.fromarray(whole).resize((count, count), Image.Resampling.BICUBIC, box=box), np.float32)


def _sized(picture: np.ndarray, count: int) -> np.ndarray:
    return picture if len(picture) == count else np.asarray(Image.fromarray(picture.astype(np.float32)).resize((count, count), Image.Resampling.BICUBIC), np.float32)


def flow(ground: np.ndarray, ends: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every point the one its water runs to, how many points send their water through it, and how high water stands before it runs on.

    The land is flooded from its edge, the lowest point first. Each point drains to the neighbour the flood came from, which is
    its lowest one, and a hollow drains over its lowest rim. A point at the edge drains to itself. `ends` names other points
    than the edge where the water ends.
    """
    rows, columns = ground.shape
    if ends is None:
        ends = np.ones(ground.shape, bool)
        ends[1:-1, 1:-1] = False
    wide = columns + 2
    level = np.full((rows + 2, wide), -np.inf)
    level[1:-1, 1:-1] = ground
    level = level.ravel().tolist()
    to = [-1] * len(level)
    for i in (*range(wide), *range(len(level) - wide, len(level)), *range(0, len(level), wide), *range(wide - 1, len(level), wide)):
        to[i] = i
    front = []
    for i in np.flatnonzero(np.pad(ends, 1)).tolist():
        to[i] = i
        front.append((level[i], i))
    heapq.heapify(front)
    order, around = [], (-wide, wide, -1, 1, -wide - 1, -wide + 1, wide - 1, wide + 1)
    while front:
        height, i = heapq.heappop(front)
        order.append(i)
        level[i] = height
        for d in around:
            if to[k := i + d] < 0:
                to[k] = i
                heapq.heappush(front, (max(height, level[k]), k))
    through = [1] * len(level)
    for i in reversed(order):
        if to[i] != i:
            through[to[i]] += through[i]
    to, through, full = (np.array(values).reshape(rows + 2, wide)[1:-1, 1:-1] for values in (to, through, level))
    return (to // wide - 1) * columns + to % wide - 1, through, full


def _smooth(line: np.ndarray, closed: bool) -> np.ndarray:
    """A line of steps from cell to cell as something that bends. Its ends stay where they are."""
    even = ndimage.gaussian_filter1d(line, 2.5, axis=0, mode="wrap" if closed else "nearest")
    if not closed:
        even[[0, -1]] = line[[0, -1]]
    return even


def _rivers(ground: np.ndarray, to: np.ndarray, area: np.ndarray, full: np.ndarray, lakes: np.ndarray, at: dict) -> list[np.ndarray]:
    """Every river from where it begins to where it joins another one, a lake or the edge: row, column, height and width of each point."""
    # A lake may lie deep in its hollow and drain through the rock. What comes into such a hollow runs to the lake and not to its rim.
    hollows, _ = ndimage.label((full - ground > 0.05) | lakes, np.ones((3, 3)))
    dry, to = np.zeros(ground.shape, bool), to.copy()
    for i, where in enumerate(ndimage.find_objects(hollows), 1):
        own = hollows[where] == i
        if (lakes[where] & own).any():
            inner = flow(ground[where], lakes[where] & own)[0]
            rows, columns = inner // own.shape[1] + where[0].start, inner % own.shape[1] + where[1].start
            to[where][own] = (rows * ground.shape[1] + columns)[own]
            dry[where] |= own
    runs, dry = (area >= at["stream"]).ravel() & ~dry.ravel(), (dry & ~lakes).ravel()
    to, height, area, columns = to.ravel(), ground.ravel(), area.ravel(), ground.shape[1]
    fed = np.zeros(len(to), bool)
    cells = np.flatnonzero(runs)
    fed[to[cells][to[cells] != cells]] = True
    taken, rivers = set(), []
    # The largest first, so that the main river is one line and its side streams end at it.
    for i in sorted(cells[~fed[cells]].tolist(), key=lambda i: -height[i]):
        line = [i]
        while line[-1] not in taken and (runs[line[-1]] or dry[line[-1]]) and to[line[-1]] != line[-1]:
            taken.add(line[-1])
            line.append(int(to[line[-1]]))
        if len(line) < 6:
            continue
        line = np.array(line)
        # Water never climbs, also where the survey saw a bridge.
        rivers.append(np.column_stack([_smooth(np.column_stack([line // columns, line % columns]).astype(float), False), np.minimum.accumulate(height[line]), at["river"] * np.sqrt(np.maximum.accumulate(np.where(dry[line], 0, area[line])))]))
    return rivers


def _shore(lake: np.ndarray) -> np.ndarray:
    """The outer edge of an area of cells, as corners in order: row and column."""
    inside = np.pad(lake, 1)
    follow = {}
    # Each side of a cell that has no neighbour leads on with the area to its right.
    for (r, c), a, b in (((-1, 0), (0, 0), (0, 1)), ((0, 1), (0, 1), (1, 1)), ((1, 0), (1, 1), (1, 0)), ((0, -1), (1, 0), (0, 0))):
        for y, x in np.argwhere(inside & ~np.roll(inside, (-r, -c), (0, 1))).tolist():
            follow.setdefault((y + a[0], x + a[1]), []).append((y + b[0], x + b[1]))
    longest = []
    while follow:
        first = spot = next(iter(follow))
        line = []
        while spot in follow:
            line.append(spot)
            following = follow[spot].pop()
            if not follow[spot]:
                del follow[spot]
            spot = following
            if spot == first:
                break
        longest = max(longest, line, key=len)
    return np.array(longest, float) - 1.5


def water(ground: np.ndarray, side: float, at: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, np.ndarray]:
    """The ground with a bed under its water, how much of each place is water, how wet the rest is, the lines of it all, and where the lakes are."""
    count, step = len(ground), side / (len(ground) - 1)
    small = min(count, at["flow_points"])
    low, cell, scale = _sized(ground, small).astype(float), side / (small - 1), (count - 1) / (small - 1)

    slope = np.hypot(*np.gradient(ground, step))
    named, _ = ndimage.label(ndimage.uniform_filter((slope < 0.0026).astype(np.float32), 5) > 0.99)
    large = np.flatnonzero(np.bincount(named.ravel()) * step**2 >= at["lake"])
    lakes, still = [], np.zeros(ground.shape, bool)
    for i, where in enumerate(ndimage.find_objects(named), 1):
        if i in large:
            # The filter took a square of two points away along the shore, and the slope a cross of one.
            wide = tuple(slice(max(s.start - 4, 0), s.stop + 4) for s in where)
            surface = float(np.median(ground[wide][named[wide] == i]))
            # A wave or a boat is not level. An island stands out of the water.
            own = ndimage.binary_dilation(ndimage.binary_dilation(named[wide] == i), np.ones((5, 5)))
            own |= ndimage.binary_fill_holes(own) & (ground[wide] < surface + 0.5)
            still[wide] |= own
            shore = _smooth(_shore(own)[:: max(1, round(8 / step))], True) + (wide[0].start, wide[1].start)
            lakes.append({"height": surface, "area": float(own.sum() * step**2), "shore": shore})

    to, through, full = flow(low)
    area = through * cell**2 / 1e6
    tilt = np.hypot(*np.gradient(low, cell))
    # Much land above and little slope make a wet place.
    wet = _band(ndimage.gaussian_filter(np.log(through * cell / np.maximum(tilt, 0.01)), 0.8), *at["wet"])
    rivers = _rivers(low, to, area, full, _sized(still.astype(np.float32), small) > 0.5, at)

    drawn = Image.fromarray((still * 255).astype(np.uint8))
    pen = ImageDraw.Draw(drawn)
    for line in rivers:
        for a, b in zip(line, line[1:]):
            pen.line([(a[1] * scale, a[0] * scale), (b[1] * scale, b[0] * scale)], fill=255, width=max(1, round(b[3] / step)))
    drawn = np.asarray(drawn) > 0
    bed = np.minimum(ndimage.distance_transform_edt(drawn).astype(np.float32) * step * at["bed"], at["deepest"])

    def place(rows, columns) -> list[list[float]]:
        return [[round(float(c * side - side / 2), 1), round(float(side / 2 - r * side), 1)] for r, c in zip(rows, columns)]

    lines = {
        "rivers": [[[*spot, round(float(height), 2), round(float(width), 1)] for spot, (_, _, height, width) in zip(place(few[:, 0] / (small - 1), few[:, 1] / (small - 1)), few)]
                   for few in (np.vstack([line[:-1][:: max(1, round(16 / cell))], line[-1:]]) for line in rivers)],
        "lakes": [{"height": round(lake["height"], 2), "area": round(lake["area"]), "shore": place(lake["shore"][:, 0] / (count - 1), lake["shore"][:, 1] / (count - 1))} for lake in sorted(lakes, key=lambda lake: -lake["area"])],
    }
    return ground - bed, drawn.astype(np.float32), np.clip(_sized(wet, count), 0, 1), lines, still


def signs(ground: np.ndarray, side: float, at: dict) -> dict[str, np.ndarray]:
    """How much of the other things one finds at a place, from 0 to 1. `at` is library.land of the settings."""
    step = side / (len(ground) - 1)
    down, right = np.gradient(ground, step)
    slope = np.degrees(np.arctan(np.hypot(down, right)))
    del down, right
    rock = _band(slope, *at["rock"])
    # What breaks off a wall comes to rest below it, at the angle at which stones hold.
    loose = np.minimum(_band(slope, *at["loose"]), 1 - rock) * _band(ndimage.gaussian_filter(rock, 60 / step), 0.05, 0.25)
    rise = ground - ndimage.gaussian_filter(ground, at["around"] / step, mode="nearest")
    return {"rock": rock, "loose": loose, "hollow": _band(-rise, 0, at["high"]), "ridge": _band(rise, 0, at["high"])}


def _under(places: np.ndarray, times: np.ndarray, reach: float, side: float, count: int) -> np.ndarray:
    """How often each place of the land lies under one of these things: once below a single one, more where they stand close."""
    step, over = side / (count - 1), np.zeros((count, count), np.float32)
    row, column = np.rint((side / 2 - places[:, 1]) / step).astype(int), np.rint((places[:, 0] + side / 2) / step).astype(int)
    np.add.at(over, (row, column), np.float32(math.pi) * (reach * times / step) ** 2)
    return ndimage.gaussian_filter(over, reach / 2 / step)


def strew(kinds: list[Strewn], ground: np.ndarray, found: dict[str, np.ndarray], side: float, at: dict) -> list[dict]:
    """Where each of them is: metres to the east and to the north, height of the ground, degrees around, times its size, and for those that
    lean how far the top goes to the east and to the north for each metre up.

    The land is cut into as many cells as there could be of a thing. One is tried in each, and the map says how often it stays.
    So they are nowhere even, never in each other, and as many as the program asks. What comes first in the program has its place first.
    What throws a shade is added to `found` as the map of that name, for the lines after it and for the engine."""
    step, made, taken, over = side / (len(ground) - 1), [], np.empty((0, 2)), 0.0
    down, right = np.gradient(ground, step) if any(kind.leans for kind in kinds) else (None, None)
    for kind in kinds:
        if kind.near is not None:
            made.append(kind.model_dump())
            continue
        # Its own chance, so that a new line does not move what the others have.
        chance = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{kind.thing} {kind.on}".encode()).digest()[:8], "big"))
        cells = max(1, round(side / math.sqrt(kind.each)))
        row, column = np.divmod(np.arange(cells**2), cells)
        spots = (np.stack([row, column]) + 0.5 + 0.7 * (chance.random((2, cells**2)) - 0.5)) / cells * (len(ground) - 1)

        def there(picture):
            return ndimage.map_coordinates(picture, spots, order=1, mode="nearest")

        height, share = there(ground), np.ones(cells**2, np.float32)
        if kind.on in ("ground", "open"):
            for name in ("rock", "loose", "wet", *(["shade"] if kind.on == "open" else [])):
                share *= 1 - there(found[name])
        else:
            share *= there(found[kind.on])
        if kind.on != "water":
            share *= 1 - there(found["water"])
        # A line across a mountain is never sharp.
        if kind.below is not None:
            share *= _band(kind.below - height, 0, at["line"])
        if kind.above is not None:
            share *= _band(height - kind.above, 0, at["line"])
        if kind.groups:
            size = max(4, math.ceil(4 * side / kind.groups))
            woods = ndimage.gaussian_filter(chance.standard_normal((size, size)), 1.0, mode="wrap")
            share *= _band(ndimage.map_coordinates(woods / woods.std(), spots / (len(ground) - 1) * (size - 1)), -0.2, 0.4)
        stay = chance.random(cells**2) < share
        turn, times = 360 * chance.random(cells**2), kind.smallest * (kind.largest / kind.smallest) ** chance.random(cells**2)
        places = np.column_stack([spots[1] * step - side / 2, side / 2 - spots[0] * step])
        if len(taken):
            stay[stay] = cKDTree(taken).query(places[stay])[0] >= at["apart"]
        about = [*places.T, height, turn, times] + ([-kind.leans * there(right), kind.leans * there(down)] if kind.leans else [])
        exact = np.array([100, 100, 100, 1, 1000, 1000, 1000][:len(about)])
        made.append({"thing": kind.thing, "on": kind.on, "sunk": kind.sunk, "at": (np.rint(np.stack(about, 1)[stay].astype(float) * exact) / exact).tolist()})
        taken = np.vstack([taken, places[stay]])
        if kind.shades is not None:
            over = over + _under(places[stay], times[stay], kind.shades, side, len(ground))
            found["shade"] = 1 - np.exp(-over)
    return made


def _model(name: str, points: np.ndarray, normals: np.ndarray, spots: np.ndarray, faces: np.ndarray, out: Path) -> list[float]:
    """One mesh as a GLB, in metres with the height upwards and the south towards the eye. Says how large it is."""
    doc, blob = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0}], "accessors": [], "bufferViews": []}, bytearray()
    has = {"POSITION": store(doc, blob, points, "VEC3", 34962), "NORMAL": store(doc, blob, normals, "VEC3", 34962), "TEXCOORD_0": store(doc, blob, spots, "VEC2", 34962)}
    doc |= {"meshes": [{"name": name, "primitives": [{"attributes": has, "indices": store(doc, blob, faces.ravel(), "SCALAR", 34963, 5125), "material": 0}]}],
            "materials": [{"name": name.partition("_")[0]}], "buffers": [{"byteLength": len(blob)}]}
    (out / f"{name}.glb").write_bytes(_pack_glb(doc, blob))
    return [round(float(v), 3) for v in np.ptp(points, axis=0)]


def _grid(rows: int, columns: int) -> np.ndarray:
    """The triangles between the points of a grid, seen from above."""
    a = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
    return np.column_stack([a, a + columns, a + 1, a + 1, a + columns, a + columns + 1]).reshape(-1, 3)


def squares(ground: np.ndarray, side: float, count: int, out: Path) -> dict[str, list[float]]:
    """The land in models that share the points of their edges. Each has a skirt, because an engine makes far ones coarser, each in its own way."""
    step, across = side / (len(ground) - 1), np.linspace(-side / 2, side / 2, len(ground))
    down, right = np.gradient(ground, step)
    cuts, sizes = np.linspace(0, len(ground) - 1, count + 1).round().astype(int), {}
    for i, (top, bottom) in enumerate(zip(cuts, cuts[1:])):
        for k, (left, end) in enumerate(zip(cuts, cuts[1:])):
            here = slice(top, bottom + 1), slice(left, end + 1)
            rows, columns = bottom - top + 1, end - left + 1
            x, z = np.meshgrid(across[here[1]], across[here[0]])
            points = np.stack([x, ground[here], z], -1).reshape(-1, 3)
            normals = np.stack([-right[here], np.ones_like(x), -down[here]], -1).reshape(-1, 3)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            spots = np.stack([x, z], -1).reshape(-1, 2) / side + 0.5
            number = np.arange(rows * columns).reshape(rows, columns)
            # Around the square with its inner side to the right. The skirt goes down from there and keeps the light of the ground.
            edge = np.concatenate([number[0, :-1], number[:-1, -1], number[-1, :0:-1], number[:0:-1, 0]])
            low = rows * columns + np.arange(len(edge))
            hem = np.column_stack([edge, np.roll(edge, -1), low, np.roll(edge, -1), np.roll(low, -1), low]).reshape(-1, 3)
            name = f"square_{i}_{k}"
            sizes[name] = _model(name, np.vstack([points, points[edge] - (0, 2 * step, 0)]), np.vstack([normals, normals[edge]]), np.vstack([spots, spots[edge]]), np.vstack([_grid(rows, columns), hem]), out)
    return sizes


def surfaces(lines: dict, still: np.ndarray, side: float, out: Path) -> dict[str, list[float]]:
    """The water itself. A river is a band along its line, and its picture is laid in metres: how far from the middle, how far along.
    It faces as its bed falls, so a shader can tell a fall from still water. A lake reaches a little under its shore, so that the ground draws the edge."""
    sizes, points, normals, spots, faces, first = {}, [], [], [], [], 0
    for river in lines["rivers"]:
        line = np.array(river)
        if len(line) < 2:
            continue
        way = np.gradient(line[:, :2], axis=0)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        half = np.maximum(line[:, 3], 1.0) * 0.65
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))])
        falls = -np.gradient(line[:, 2]) / np.maximum(np.gradient(run), 1e-9)
        faces_to = np.column_stack([way[:, 0] * falls, np.ones(len(run)), -way[:, 1] * falls])
        for bank in (-half, half):
            at = line[:, :2] + np.column_stack([way[:, 1], -way[:, 0]]) * bank[:, None]
            points.append(np.column_stack([at[:, 0], line[:, 2] - 0.1, -at[:, 1]]))
            normals.append(faces_to / np.linalg.norm(faces_to, axis=1, keepdims=True))
            spots.append(np.column_stack([bank, run]))
        a = first + np.arange(len(line) - 1)
        faces.append(np.column_stack([a, a + len(line), a + 1, a + 1, a + len(line), a + len(line) + 1]).reshape(-1, 3))
        first += 2 * len(line)
    if points:
        points = np.vstack(points)
        sizes["river"] = _model("river", points, np.vstack(normals), np.vstack(spots), np.vstack(faces), out)
    if lines["lakes"]:
        every = max(1, round(8 / (side / (len(still) - 1))))
        coarse = ndimage.maximum_filter(still, 2 * every + 1)[::every, ::every]
        named, _ = ndimage.label(coarse, np.ones((3, 3)))
        across = np.linspace(-side / 2, side / 2, len(still))[::every]
        points, faces, first = [], [], 0
        for lake in lines["lakes"]:
            # Its own area is the one that its shore runs through.
            at = np.searchsorted(across, lake["shore"][0][0]).clip(0, len(across) - 1), np.searchsorted(across, -lake["shore"][0][1]).clip(0, len(across) - 1)
            near = named[max(at[1] - 2, 0):at[1] + 3, max(at[0] - 2, 0):at[0] + 3]
            own = named == near.max()
            corners = np.flatnonzero(own)
            number = np.full(own.size, -1)
            number[corners] = first + np.arange(len(corners))
            all_four = _grid(*own.shape)
            all_four = number[all_four[(number[all_four] >= 0).all(axis=1)]]
            row, column = np.divmod(corners, own.shape[1])
            points.append(np.column_stack([across[column], np.full(len(corners), lake["height"] - 0.05), across[row]]))
            faces.append(all_four)
            first += len(corners)
        points = np.vstack(points)
        sizes["lake"] = _model("lake", points, np.tile((0.0, 1.0, 0.0), (len(points), 1)), points[:, [0, 2]], np.vstack(faces), out)
    return sizes


def _look(ground: np.ndarray, found: dict[str, np.ndarray], side: float, strewn: list[dict]) -> Image.Image:
    """The land from above in the light of an afternoon, with what the maps found in colours and what is strewn as dark dots. Only for a person to look at."""
    every = max(1, len(ground) // 1400)
    ground, found = ground[::every, ::every], {name: picture[::every, ::every] for name, picture in found.items()}
    down, right = np.gradient(ground, side / (len(ground) - 1))
    light = np.clip((0.55 * right + 0.55 * down + 0.63) / np.sqrt(1 + right**2 + down**2), 0, 1)
    paint = np.ones((*ground.shape, 3)) * (0.52, 0.60, 0.40)
    for name, colour in {"wet": (0.25, 0.45, 0.25), "loose": (0.72, 0.66, 0.55), "rock": (0.60, 0.59, 0.60), "water": (0.15, 0.40, 0.65)}.items():
        paint += found[name][..., None] * (np.array(colour) - paint)
    for kind in strewn:
        if kind.get("at"):
            east, north = np.array([spot[:2] for spot in kind["at"]]).T / side
            paint[np.rint((0.5 - north) * (len(ground) - 1)).astype(int), np.rint((east + 0.5) * (len(ground) - 1)).astype(int)] *= 0.45
    return Image.fromarray((np.clip(paint * (0.25 + 0.95 * light[..., None]), 0, 1) * 255).astype(np.uint8))


def lay(files: list[Path], centre, side: float, out: Path, settings: ResolvedSettings, cut: int | None = None, kinds: list[Strewn] = ()) -> dict:
    """Write the height map of a land and the maps beside it, and say what is needed to put them into an engine."""
    at = settings.get("library.land")
    ground = heights(files, centre, side, at["points"])
    found = signs(ground, side, at)
    ground, found["water"], wet, lines, still = water(ground, side, at)
    found["wet"] = np.maximum(wet * (1 - found["rock"]), found["water"])
    lowest, highest = float(ground.min()), float(ground.max())
    Image.fromarray(np.round((ground - lowest) / max(highest - lowest, 1e-6) * 65535).astype(np.uint16)).save(out / "height.png")
    (out / "waters.json").write_text(json.dumps(lines) + "\n", encoding="utf-8")
    boxes = {**squares(ground, side, cut, out), **surfaces(lines, still, side, out)} if cut else {}
    strewn = strew(kinds, ground, found, side, at)
    maps = [name for name in (*SIGNS, "shade") if name in found]
    for name in maps:
        Image.fromarray(np.round(found[name] * 255).astype(np.uint8)).save(out / f"{name}.png")
    if strewn:
        (out / "strewn.json").write_text(json.dumps(strewn, separators=(",", ":")) + "\n", encoding="utf-8")
    _look(ground, found, side, strewn).save(out / "look.jpg", quality=92)
    return {"files": {"height": "height.png", **{name: f"{name}.png" for name in maps}, "waters": "waters.json", **({"strewn": "strewn.json"} if strewn else {}), **{name: f"{name}.glb" for name in boxes}}, "points": len(ground), "lowest": round(lowest, 2), "highest": round(highest, 2),
            "share": {name: round(float(found[name].mean()), 3) for name in maps}, "rivers": len(lines["rivers"]), "lakes": len(lines["lakes"]), **({"strewn": [{"thing": kind["thing"], "on": kind["on"], **({"count": len(kind["at"])} if "at" in kind else {"near": kind["near"]})} for kind in strewn]} if strewn else {}), **({"boxes": {f"{name}.glb": box for name, box in boxes.items()}} if boxes else {})}
