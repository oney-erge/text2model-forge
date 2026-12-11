"""100STYLE style clips for characters (persona styles, 10-11 December; docs/data-curation-plan.md 11E).

D2.1's accepted 100STYLE windows of a style, as 4 s reference clips: walks straightened first (100STYLE's performers
walk circles at up to ~45 degrees a second) and cropped to their straightest 4 s, idles their first 4 s, crops of a take
at least 2 s apart. Shared by the data builds (d7-characters/persona-style, plain-walks) and the character lookup
(``forge_motion.characters``).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ...articulation.motion import MotionClip, clip_world, joint_positions, quat_multiply
from .loop import load_clip
from .rigs import body_scale

WINDOW = 120
MIN_GAP = 60                       # crops of one take start at least 2 s apart
MAX_STRAIGHTEN_DEG = 180.0         # the most path turn taken out of one 4 s crop (100STYLE circles at up to ~45 deg/s)


def take_style(row: dict) -> str:
    """"100style-Heavyset_FW" -> "heavyset", the lexicon's spelling of a 100STYLE style."""
    return row["take_id"].split("-", 1)[1].rsplit("_", 1)[0].lower()


def best_crop(spec, clip) -> tuple[int, float, float, float] | None:
    P = joint_positions(clip_world(spec, clip))
    h = body_scale(spec)
    root = P[:, 0, :2]
    hips = [j for j, s in enumerate(spec.joints) if s.semantic in ("thigh_l", "thigh_r")]
    across = P[:, hips[0], :2] - P[:, hips[1], :2]
    heading = np.degrees(np.unwrap(np.arctan2(across[:, 1], across[:, 0])))
    best = None
    for s in range(0, clip.frames - WINDOW + 1, 5):
        seg = root[s:s + WINDOW]
        d = seg[-1] - seg[0]
        length = float(np.linalg.norm(d)) + 1e-9
        rel = seg - seg[0]
        lateral = float(np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]).max() / length / h)
        turn = abs(float(heading[s + WINDOW - 1] - heading[s]))
        if best is None or turn + 100 * lateral < best[0]:
            best = (turn + 100 * lateral, s, turn, lateral, length / h)
    return best[1:] if best else None


def straighten(spec, clip) -> tuple[MotionClip, np.ndarray]:
    """The walk with its path's slow turn taken out, and the turn removed at each frame (degrees)."""
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    p = clip.root_translation[:, :2]
    k = 15
    ahead, behind = np.r_[p[k:], np.repeat(p[-1:], k, 0)], np.r_[np.repeat(p[:1], k, 0), p[:-k]]
    v = ahead - behind
    heading = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    kernel = np.ones(31) / 31
    heading = np.convolve(np.pad(heading, 15, mode="edge"), kernel, mode="valid")
    turn = heading[0] - heading                                   # the turn that puts each frame on the first heading
    half = turn / 2
    qz = np.stack([np.zeros_like(half), np.zeros_like(half), np.sin(half), np.cos(half)], axis=-1)
    rotations = clip.rotations.copy()
    rotations[:, root] = quat_multiply(qz, rotations[:, root])
    step = np.diff(clip.root_translation, axis=0)
    c, s_ = np.cos(turn[1:]), np.sin(turn[1:])
    step[:, 0], step[:, 1] = c * step[:, 0] - s_ * step[:, 1], s_ * step[:, 0] + c * step[:, 1]
    path = np.vstack([clip.root_translation[:1], clip.root_translation[:1] + np.cumsum(step, axis=0)])
    return (MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=path,
                       name=clip.name, source=clip.source, licence=clip.licence), np.degrees(turn))


def style_crops(d21: Path, styles) -> tuple[dict, list[dict]]:
    """Reference clips (one per crop) and their records, for every accepted 100STYLE walk_forward and idle window of
    ``styles`` (100STYLE spellings: "heavyset", "neutral") in D2.1 at ``d21``."""
    rows = [json.loads(line) for line in (Path(d21) / "manifest.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["source_id"] == "100style" and r.get("review") == "accepted"
            and r["action"] in ("walk_forward", "idle") and take_style(r) in styles]
    references, crops, starts = {}, [], defaultdict(list)
    for row in sorted(rows, key=lambda r: (-r["window"]["frames"], r["row_id"])):
        spec, clip = load_clip(Path(d21) / row["file"])
        if clip.frames < WINDOW:
            continue
        if row["action"] == "walk_forward":
            clip, removed = straighten(spec, clip)
            crop = best_crop(spec, clip)
            if not crop or crop[1] >= 15 or crop[2] >= 0.08 or crop[3] <= 0.8:
                continue
            taken = float(np.ptp(removed[crop[0]:crop[0] + WINDOW]))
            if taken > MAX_STRAIGHTEN_DEG:
                continue
            start, numbers = crop[0], {"turn_deg": round(crop[1], 1), "lateral_h": round(crop[2], 3),
                                       "travel_h": round(crop[3], 2), "straightened_deg": round(taken, 1)}
        else:
            start, numbers = 0, {}
        absolute = row["window"]["start_frame"] + start
        if any(abs(absolute - other) < MIN_GAP for other in starts[row["take_id"], row["action"]]):
            continue
        starts[row["take_id"], row["action"]].append(absolute)
        cut = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[start:start + WINDOW],
                         root_translation=clip.root_translation[start:start + WINDOW], name=row["take_id"],
                         source=row["row_id"], licence=row["rights"]["licence"])
        key = f"s{len(references):03d}"
        # The clip is named by its take: rows then say "100style/human:<take>", the take's own performance (release).
        references[key] = {"spec": spec, "clips": {row["take_id"]: cut}, "rig": "100style/human",
                           "source_sha256": row["file_sha256"], "fps_source": clip.fps}
        crops.append({"key": key, "row_id": row["row_id"], "take_id": row["take_id"], "action": row["action"],
                      "style100": take_style(row), "style": row["style"], "start": start, **numbers})
    return references, crops
