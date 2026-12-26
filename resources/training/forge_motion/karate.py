"""Karate capture as takes: named kicks, punches, and what a person does who is attacked with them (23 December).

    python -m forge_motion.karate --points FOLDER --out RUN --tasks TAKES_BY_TASK.json

Source: "Multimodal dataset of 37 Kyokushin karate athletes" (figshare 12315629, CC0; Szczesna et al., Scientific Data 2021). Its
C3D files hold the segment origins of a Plug-in Gait solve, which are the knees, ankles, shoulders, elbows and wrists. The hips are not
among them in most files: a hip is the point that stays fixed in the pelvis and lies on the thigh's axis in every frame, which is
0.0 mm from the solved hip in the files that have both.

A file is one technique (S01 to S05) in one condition: E01 in the air, E03 against a person, E04 being attacked. A file with two people
gives two takes, and the attacker's blows say when the other one answers them.

The points go through ``keypoint_fit`` like AIST++'s, and the feet and hands, which have no keypoints there, are turned by their own
markers. Limbs that the fit stores half a turn round are turned back (``untwist``)."""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.articulation.motion import MotionClip, bind_matrices, clip_world, joint_positions, matrix_to_quat, quat_to_matrix, rest_world
from text2model_forge.learn import keypoint_fit
from text2model_forge.learn.curation import convert as pc
from text2model_forge.learn.curation.paths import RunPaths
from text2model_forge.learn.mocap_formats import MocapMotion

SOURCE, LICENCE, URL = "kyokushin-karate", "CC0 1.0", "https://doi.org/10.6084/m9.figshare.12315629"
FPS, GAP_S = 30.0, 0.2
TECHNIQUES = {"S01": "punch", "S02": "kick", "S03": "kick", "S04": "kick", "S05": "kick"}
ORIGINS = {"shoulder": "CLO", "elbow": "HUO", "wrist": "RAO", "knee": "FEO", "ankle": "TIO"}
EXTRA = ("l_toe", "r_toe", "l_heel", "r_heel", "l_hand", "r_hand")                     # after the 17 keypoints, turned with them
# What each task shows: the action, what is said of one blow and of several in a row, and the plain sentence it also answers to.
# The answers to a punch (S01) are too small to see and are left out.
SAID: dict[str, tuple[str, tuple[str, ...], str, str]] = {
    "karate-S01-attack": ("punch", ("throws a reverse punch", "punches straight ahead from the hip", "does a karate punch"), "throws {n} reverse punches in a row", ""),
    "karate-S02-attack": ("kick", ("throws a front kick", "kicks straight ahead", "does a karate front kick"), "throws {n} front kicks in a row", "A person kicks."),
    "karate-S03-attack": ("kick", ("throws a low roundhouse kick", "swings a kick at the legs from the side", "does a low kick"), "throws {n} low roundhouse kicks in a row", ""),
    "karate-S04-attack": ("kick", ("throws a high roundhouse kick", "swings a kick at head height", "does a high kick"), "throws {n} high roundhouse kicks in a row", ""),
    "karate-S05-attack": ("kick", ("throws a spinning back kick", "spins around and kicks", "does a spinning kick"), "throws {n} spinning back kicks in a row", ""),
    "karate-S02-defend": ("block", ("blocks a front kick with the arms", "blocks a kick with the forearms", "blocks a kick to the body"), "blocks {n} front kicks in a row", "A person blocks."),
    "karate-S03-defend": ("block", ("raises a leg to block a low kick", "blocks a low kick with the shin", "checks a low kick"), "blocks {n} low kicks in a row with the shin", ""),
    "karate-S04-defend": ("block", ("raises the arms to block a high kick", "blocks a kick to the head", "covers the head with both arms"), "blocks {n} high kicks in a row", "A person blocks."),
    "karate-S05-defend": ("block", ("blocks a spinning kick with the arms", "stops a spinning kick with the forearms", "blocks a spinning kick"), "blocks {n} spinning kicks in a row", "A person blocks."),
}
WHO, COUNT = ("A person", "Someone", "The character", "The fighter", "A man", "A woman"), {2: "two", 3: "three", 4: "four"}
FLAT = np.array([0.0, -1.0, 0.0])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def hip(pelvis: np.ndarray, axes: np.ndarray, knee: np.ndarray, along: np.ndarray) -> np.ndarray:
    """The hip's track: the point fixed in the pelvis (origin (T, 3), axes (T, 3, 3) in columns) that is nearest to the thigh's line
    (from ``knee`` along ``along``) in all frames."""
    across = np.eye(3) - along[:, :, None] * along[:, None, :]
    a, b = across @ axes, np.einsum("tij,tj->ti", across, knee - pelvis)
    good = np.isfinite(a).all((1, 2)) & np.isfinite(b).all(1)
    offset = np.linalg.lstsq(a[good].reshape(-1, 3), b[good].reshape(-1), rcond=None)[0]
    return pelvis + np.einsum("tij,j->ti", axes, offset)


def keypoints(points: dict[str, np.ndarray]) -> np.ndarray:
    """(T, 23, 3): COCO-17 and ``EXTRA``, from one body's points."""
    pelvis = points["PELO"]
    axes = np.stack([_unit(points[k] - pelvis) for k in ("PELA", "PELL", "PELP")], axis=-1)
    where = {"nose": points["HEDA"]}
    for side, s in (("l", "L"), ("r", "R")):
        where |= {f"{side}_{part}": points[s + origin] for part, origin in ORIGINS.items()}
        where[f"{side}_hip"] = hip(pelvis, axes, points[s + "FEO"], _unit(points[s + "FEP"] - points[s + "FEO"]))
        where[f"{side}_ear"] = (points[s + "FHD"] + points[s + "BHD"]) / 2
        where[f"{side}_eye"] = points[s + "FHD"]
        where |= {f"{side}_toe": points[s + "TOE"], f"{side}_heel": points[s + "HEE"], f"{side}_hand": points[s + "HNO"]}
    return np.stack([where[name] for name in (*keypoint_fit.COCO17, *EXTRA)], axis=1).astype(np.float64)


def at_30(track: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """The track at 30 frames a second, each frame the mean of the 25 ms around it, and which of its frames are real: gaps up to
    ``GAP_S`` are bridged."""
    frames = len(track)
    seen = np.isfinite(track).all(-1)
    t, out = np.arange(frames), track.copy()
    real = np.ones(frames, bool)
    for n in range(track.shape[1]):
        if not seen[:, n].any():
            return track[:0], real[:0]
        known = t[seen[:, n]]
        for k in range(3):
            out[:, n, k] = np.interp(t, known, track[known, n, k])
        before = np.where(seen[:, n], t, -10**9)
        after = np.where(seen[:, n], t, 10**9)
        gap = np.minimum.accumulate(after[::-1])[::-1] - np.maximum.accumulate(before)
        real &= gap <= GAP_S * rate
    half = max(1, int(round(0.0125 * rate)))
    padded = np.pad(out, ((half, half), (0, 0), (0, 0)), mode="edge")
    total = np.cumsum(np.concatenate([np.zeros((1, *out.shape[1:])), padded]), axis=0)
    smooth = (total[2 * half + 1:] - total[:-2 * half - 1]) / (2 * half + 1)
    at = np.arange(0, frames - 1, rate / FPS)
    low = at.astype(int)
    share = (at - low)[:, None, None]
    return smooth[low] * (1 - share) + smooth[np.minimum(low + 1, frames - 1)] * share, real[low]


def _longest(real: np.ndarray) -> tuple[int, int]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], real.astype(int), [0]])))
    if not len(edges):
        return 0, 0
    runs = edges.reshape(-1, 2)
    start, stop = runs[int(np.argmax(runs[:, 1] - runs[:, 0]))]
    return int(start), int(stop)


def _with_feet_and_hands(spec, clip: MotionClip, kp: np.ndarray) -> MotionClip:
    """The feet along their heel-to-toe line, level when they stand; the hands along their own line, bent at most 70 degrees."""
    index = {joint.semantic: n for n, joint in enumerate(spec.joints) if joint.semantic}
    names = [*keypoint_fit.COCO17, *EXTRA]
    world, rest = clip_world(spec, clip)[..., :3, :3], joint_positions(rest_world(spec))
    rest_turn = rest_world(spec)[..., :3, :3]
    rotations = clip.rotations.copy()
    for side in ("l", "r"):
        toe, heel, ankle = (kp[:, names.index(f"{side}_{part}")] for part in ("toe", "heel", "ankle"))
        along, up = _unit(toe - heel), ankle - (toe + heel) / 2
        slow = np.linalg.norm(np.gradient((toe + heel) / 2, axis=0), axis=1) * FPS < 0.15
        low = np.maximum(toe[:, 2], heel[:, 2]) < np.percentile(np.maximum(toe[:, 2], heel[:, 2]), 5) + 0.03
        standing = slow & low if (slow & low).sum() >= 5 else low
        tilt = float(np.median(np.arcsin(np.clip(along[standing, 2], -1, 1))))                  # the markers sit at different heights
        top = _unit(up - along * (up * along).sum(1, keepdims=True))
        live = keypoint_fit._frame(along * np.cos(tilt) - top * np.sin(tilt), top)
        still = keypoint_fit._frame(FLAT, np.array([0.0, 0.0, 1.0]))
        foot, shin = index[f"foot_{side}"], index[f"calf_{side}"]
        rotations[:, foot] = _local(spec, foot, world[:, shin], live @ still.T @ rest_turn[foot])
        hand, arm = index[f"hand_{side}"], index[f"lower_arm_{side}"]
        line = _unit(rest[hand] - rest[arm])
        turn = world[:, arm] @ rest_turn[arm].T                                                  # how far the forearm turned from rest
        now, want = turn @ line, _unit(kp[:, names.index(f"{side}_hand")] - kp[:, names.index(f"{side}_wrist")])
        axis = np.cross(now, want)
        size = np.linalg.norm(axis, axis=1)
        angle = np.minimum(np.arctan2(size, (now * want).sum(1)), np.radians(70.0))
        half = np.concatenate([axis / np.maximum(size, 1e-9)[:, None] * np.sin(angle / 2)[:, None], np.cos(angle / 2)[:, None]], axis=1)
        rotations[:, hand] = _local(spec, hand, world[:, arm], quat_to_matrix(half) @ turn @ rest_turn[hand])
    return MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=rotations, root_translation=clip.root_translation, name=clip.name,
                      source=clip.source, licence=clip.licence)


def _local(spec, n: int, parent_world: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The joint's own turn (T, 4) that gives it the world rotation ``target`` under its parent's."""
    return matrix_to_quat(np.swapaxes(parent_world @ bind_matrices(spec)[n, :3, :3], -1, -2) @ target)


def fitted(track: np.ndarray, real: np.ndarray, take_id: str, performer: str, source: str = SOURCE) -> tuple[dict, int] | None:
    """The converted take (``convert.canonicalize``'s answer) of 23 points at 30 frames a second, and the first of the frames that it
    holds: the longest stretch in which every point is ``real``."""
    from .untwist import limbs_turned_back, without_flips

    start, stop = _longest(real)
    if stop - start < 90:
        return None
    kp = keypoint_fit.canonicalize(track[start:stop])
    spec, clip = keypoint_fit.fit(kp, fps=FPS, name=take_id)
    clip = _with_feet_and_hands(spec, clip, kp)
    done = pc.canonicalize(MocapMotion(spec=spec, clip=clip, coordinate_system="Z up (keypoint fit)", joint_ids_by_source_name={}), source_id=source,
                           take_id=take_id, performer_id=performer, rig_id=performer, up="z")
    if "spec" not in done:
        return None
    steady, _ = without_flips(done["spec"], done["clip"])
    done["clip"], _ = limbs_turned_back(done["spec"], steady)
    return done, start


def take_of(points: dict[str, np.ndarray], rate: float, take_id: str, performer: str) -> tuple[dict, int] | None:
    """``fitted``, from one body's points as the C3D file has them."""
    return fitted(*at_30(keypoints(points), rate), take_id, performer)


def blows(points: dict[str, np.ndarray], rate: float, technique: str) -> list[int]:
    """When this body strikes: the 30-a-second frames at which its hand (S01) or foot is fastest against its pelvis."""
    from .events import _peaks

    track, _ = at_30(np.stack([points["PELO"], *(points[s + ("RAO" if technique == "S01" else "TIO")] for s in "LR")], axis=1).astype(np.float64), rate)
    if len(track) < 60:
        return []
    speed = np.linalg.norm(np.diff(track[:, 1:] - track[:, :1], axis=0), axis=-1).max(axis=1) * FPS
    return _peaks(speed, max(3.0, 0.6 * float(np.percentile(speed, 99.7))), int(1.2 * FPS))


def convert_file(job: tuple[str, str]) -> list[tuple[str, str]]:
    """One file's points -> its takes, saved; returns (task, take id) of each."""
    file = Path(job[0])
    pc.configure(RunPaths.of(job[1]))
    named = re.search(r"-(B\d+)-(S\d\d)-(E\d\d)-(T\d\d)", file.stem)
    if not named or named.group(2) not in TECHNIQUES:
        return []
    athlete, technique, condition, _ = named.groups()
    with np.load(file, allow_pickle=False) as data:
        rate, bodies = float(data["rate"]), {}
        for who in (str(w) for w in data["who"]):
            bodies[who] = {key.split(":", 1)[1]: data[key].astype(np.float64) for key in data.files if key.startswith(f"{who}:")}
    if athlete not in bodies and len(bodies) == 1:
        bodies = {athlete: next(iter(bodies.values()))}
    found = []
    for who, points in bodies.items():
        attacks = condition == "E01" or (condition == "E03") == (who == athlete)
        other = next((p for name, p in bodies.items() if name != who), None)
        if not attacks and other is None:
            continue
        take_id = f"{SOURCE}-{file.stem}-{who}"
        try:
            made = take_of(points, rate, take_id, f"{SOURCE}-{who}")
        except (KeyError, np.linalg.LinAlgError, ValueError):
            continue
        if made is None:
            continue
        done, start = made
        at = [frame - start for frame in blows(points if attacks else other, rate, technique)]
        frames = done["clip"].frames
        provenance = {"source_id": SOURCE, "licence": LICENCE, "url": URL, "file": file.stem, "bucket": "commercial", "use": "commercial",
                      "attribution": "Szczesna et al., Multimodal dataset of 37 Kyokushin karate athletes, figshare 2021",
                      "at": [frame for frame in at if 0 <= frame < frames]}
        role = "attack" if attacks else "defend"
        pc._save_converted(done["output"], done["spec"], done["clip"], source_id=SOURCE, take_id=take_id, performer_id=f"{SOURCE}-{who}",
                           rig_id=f"{SOURCE}-{who}", caption_original=f"{technique} {condition} {role}", fps_source=rate, units_to_m=1.0,
                           rest_height=float(done["measurements"]["rest_height"]), ground_z_source=float(done["measurements"]["ground_z_source"]),
                           transform=done["transform"], provenance=json.dumps(provenance, sort_keys=True), flags=done["flags"], measurements=done["measurements"])
        found.append((f"karate-{technique}-{role}", take_id))
    return found


def said(task: str, blows_shown: int, side: str) -> tuple[str, list[str]]:
    """The caption of a window and its other wordings. ``side``: the foot or hand that strikes, "" where it is not named."""
    action, ways, several, plain = SAID[task]
    limb = f" with the {side} {'hand' if action == 'punch' else 'foot'}" if side and action != "block" else ""
    if blows_shown > 1:
        ways, plain = (several.format(n=COUNT[min(blows_shown, 4)]),), ""
    texts = [f"{who} {way}{limb}." for way in ways for who in WHO]
    return texts[0], texts[1:] + [f"A person {way}." for way in ways if limb] + [plain, plain] * bool(plain)


def arms_out(spec, positions: np.ndarray, h: float) -> np.ndarray:
    """The frames of the pose a marker system is started in (both hands held level with the shoulders, far apart), with the way
    into it and out of it. A blow that throws the arms wide for a moment is not one."""
    at = {joint.semantic: n for n, joint in enumerate(spec.joints) if joint.semantic}
    p = positions / h
    apart = np.linalg.norm(p[:, at["hand_l"]] - p[:, at["hand_r"]], axis=1)
    level = np.maximum(np.abs(p[:, at["hand_l"], 2] - p[:, at["upper_arm_l"], 2]), np.abs(p[:, at["hand_r"], 2] - p[:, at["upper_arm_r"], 2]))
    held, found = (apart > 0.72) & (level < 0.15), np.zeros(len(p), bool)
    edges = np.flatnonzero(np.diff(np.r_[False, apart > 0.5, False].astype(np.int8)))
    for start, end in zip(edges[::2], edges[1::2]):
        at_the_end = start == 0 or end == len(p)
        if held[start:end].sum() >= (1 if at_the_end else 6):
            found[start:end] = True
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--only", default="", help="only files whose name has this")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    files = [str(path) for path in sorted(args.points.glob("*.npz")) if re.search(args.only, path.name)]
    tasks: dict[str, list[list[str]]] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for rows in pool.map(convert_file, [(file, str(args.out)) for file in files], chunksize=2):
            for task, take in rows:
                tasks.setdefault(task, []).append([take])
    args.tasks.write_text(json.dumps(tasks, indent=0), encoding="utf-8")
    print({task: len(takes) for task, takes in sorted(tasks.items())}, "from", len(files), "files")


if __name__ == "__main__":
    main()
