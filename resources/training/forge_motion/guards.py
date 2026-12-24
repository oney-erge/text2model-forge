"""Guarding with a sword in both hands, as takes that say what they show (24 December).

    python -m forge_motion.guards --zip animation_data.zip --out RUN

Source: "Dataset for Touché: Data-Driven Interactive Sword Fighting in Virtual Reality" (University of Bath, 10.15125/BATH-00754,
CC BY 4.0; Dehesa, Vidler, Lutteroth and Padget, 2020). One fighter stands and follows the blows of an opponent with a two-handed
sword, 14 minutes at 30 frames a second, solved to a skeleton in left-handed axes. Its rest pose is not given, so the joints go through
``keypoint_fit`` like the other captures (``karate.fitted``).

A parry is the hands' way out of the guard they are held in; its sentence says where they get to, high or low and on which side. The
way back is not counted. A window with more than one says that several blows are parried, and one where the hands keep still shows a
fighter who waits on guard."""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.articulation.motion import quat_to_matrix
from text2model_forge.learn import keypoint_fit
from text2model_forge.learn.curation import convert as pc
from text2model_forge.learn.curation import profile_d21
from text2model_forge.learn.curation.paths import RunPaths

from . import karate
from .events import WINDOW, _peaks
from .told import Told, save, swapped

SOURCE, LICENCE, URL = "bath-touche", "CC BY 4.0", "https://doi.org/10.15125/BATH-00754"
CREDIT = "Dehesa, Vidler, Lutteroth and Padget, Dataset for Touché: Data-Driven Interactive Sword Fighting in Virtual Reality, University of Bath, 2020"
RIGHT_HANDED = np.array([-1.0, 1.0, 1.0])
LEAST, APART, AT = 0.35, 12, 50                       # a parry's hand speed (body heights a second); frames
OUT, REACH = 0.10, 30                                 # how far from the guard a parry gets (body heights), and within how many frames
STILL = 0.22                                          # hands slower than this in every frame of a window: waiting
WHO = ("A person", "The character", "The knight", "The warrior", "Someone")
SWORD = ("with a two-handed sword", "with a longsword held in both hands", "holding a sword with both hands")


def bones(source: Path, name: str) -> dict[str, np.ndarray]:
    """One CSV of the archive: joint positions in metres (T, joints, 3) and the head's axes (T, 3, 3), Z up and right-handed."""
    with zipfile.ZipFile(source) as archive, archive.open(name) as raw:
        text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
        head = next(text).rstrip().split(",")
        at = {column: n for n, column in enumerate(head)}
        names = [bone for bone in dict.fromkeys(column.split(":")[0] for column in head) if bone]
        wanted = [at[f"{bone}:cs:position:{k}"] for bone in names for k in "xyz"] + [at[f"head:cs:quaternion:{k}"] for k in "wxyz"]
        rows = [[float(cells[n] or "nan") for n in wanted] for cells in (line.rstrip().split(",") for line in text) if len(cells) >= len(head) - 1]
    data = np.array(rows).reshape(len(rows), -1)
    found = {bone: data[:, 3 * n:3 * n + 3] * RIGHT_HANDED / 100.0 for n, bone in enumerate(names)}
    quat = data[:, 3 * len(names):]
    found["head_axes"] = quat_to_matrix(quat / np.linalg.norm(quat, axis=1, keepdims=True)) * RIGHT_HANDED[None, :, None]
    return found


def keypoints(bone: dict[str, np.ndarray]) -> np.ndarray:
    """(T, 23, 3): COCO-17 and ``karate.EXTRA``. The face is put on the head's own axes: the one that points up and the one that
    looks where the feet point; which they are is read from the file."""
    unit = karate._unit
    side = unit(bone["l_arm"] - bone["r_arm"])
    toes = sum(bone[f"end_{s}_ball"] - bone[f"{s}_ball"] for s in "lr")
    ahead = np.cross(side, [0.0, 0.0, 1.0])
    ahead *= np.where((ahead * toes).sum(axis=1).mean() < 0, -1.0, 1.0)
    axes = bone["head_axes"]
    up = int(np.argmax(np.abs(axes[:, 2].mean(axis=0))))
    look = max((k for k in range(3) if k != up), key=lambda k: abs(float((axes[:, :, k] * ahead).sum(axis=1).mean())))
    top = axes[:, :, up] * np.sign(axes[:, 2, up].mean())
    face = axes[:, :, look] * np.sign((axes[:, :, look] * ahead).sum(axis=1).mean())
    left = np.cross(top, face)
    middle = bone["head"] + 0.09 * top
    where = {"nose": middle + 0.11 * face}
    for name, s, way in (("l", "l", 1.0), ("r", "r", -1.0)):
        where |= {f"{name}_ear": middle + way * 0.075 * left, f"{name}_eye": middle + 0.09 * face + way * 0.03 * left + 0.03 * top}
        where |= {f"{name}_{part}": bone[f"{s}_{joint}"] for part, joint in
                  (("shoulder", "arm"), ("elbow", "elbow"), ("wrist", "wrist"), ("hip", "leg"), ("knee", "knee"), ("ankle", "ankle"))}
        along = unit(bone[f"end_{s}_ball"] - bone[f"{s}_ball"])
        where |= {f"{name}_toe": bone[f"{s}_ball"] + 0.05 * along, f"{name}_heel": bone[f"{s}_ball"] - 0.20 * along,
                  f"{name}_hand": bone[f"{s}_wrist"] + 0.08 * unit(bone[f"{s}_wrist"] - bone[f"{s}_elbow"])}
    return np.stack([where[name] for name in (*keypoint_fit.COCO17, *karate.EXTRA)], axis=1)


def place(high: float, across: float) -> str:
    """Where the hands arrive, in words: ``high`` over the hips (1 at the shoulders), ``across`` to the person's left of where the
    guard is held (body heights)."""
    level = "high" if high > 0.95 else "low" if high < 0.10 else ""
    side = "on the left" if across > 0.07 else "on the right" if across < -0.07 else ""
    return " ".join(word for word in (level, side) if word)


def said(kind: str, where: str = "") -> tuple[str, ...]:
    """The caption of a window and its other wordings. ``kind``: "one" guard, "several", or "wait"."""
    if kind == "wait":
        ways = ("stands on guard {sword}", "waits in a fighting stance {sword}", "holds the guard {sword}")
    elif kind == "several":
        ways = ("parries several blows {sword}", "blocks one blow after another {sword}", "defends {sword}")
    else:
        put = f" {where}" if where else ""
        ways = (f"parries a blow{put} {{sword}}", f"blocks{put} {{sword}}", f"guards{put} {{sword}}")
    texts = [f"{who} {way.format(sword=sword)}." for way in ways for who, sword in zip(WHO, SWORD * 2)]
    plain = {"wait": "A person stands on guard with a sword.", "several": "A person parries with a sword.", "one": "A person blocks with a sword."}[kind]
    return (*texts, plain, plain)


def told(take: profile_d21.Take) -> list[Told]:
    """The windows of a take: one for each guard, and the stretches where nothing comes."""
    p = take.positions / take.h
    at = {joint.semantic: n for n, joint in enumerate(take.spec.joints) if joint.semantic}
    hips, shoulders = p[:, at["pelvis"]], (p[:, at["upper_arm_l"]] + p[:, at["upper_arm_r"]]) / 2
    hands = (p[:, at["hand_l"]] + p[:, at["hand_r"]]) / 2
    facing = profile_d21._facing(take.spec, take.positions)[:, :2]
    away = hands - hips
    # The hands from the hips in the body's own axes: ahead, to the left, up.
    own = np.stack([(away[:, :2] * facing).sum(axis=1), away[:, 1] * facing[:, 0] - away[:, 0] * facing[:, 1], away[:, 2]], axis=1)
    speed = np.r_[0.0, np.linalg.norm(np.diff(own, axis=0), axis=1)] * take.clip.fps
    guard = np.median(own, axis=0)                                                   # it is held most of the time
    out = np.linalg.norm(own - guard, axis=1)
    parries = []
    for move in _peaks(speed, LEAST, APART):
        reached = move + int(np.argmax(out[move:move + REACH]))
        before = float(out[max(0, move - 10)])
        if out[reached] >= OUT and out[reached] > before + OUT / 2 and (not parries or reached > parries[-1][1]):
            parries.append((move, reached))
    high = own[:, 2] / np.maximum(shoulders[:, 2] - hips[:, 2], 1e-6)
    found = []
    for move, reached in parries:
        shift = int(hashlib.sha1(f"{take.take_id}{move}".encode()).hexdigest(), 16) % 9 - 4
        start = move - AT + shift
        if start < 0 or start + WINDOW > len(p):
            continue
        shown = sum(start - 10 <= other <= start + WINDOW - 12 for other, _ in parries)      # also one whose arms are still up
        words = said("one", place(float(high[reached]), float(own[reached, 1] - guard[1]))) if shown == 1 else said("several")
        found.append(Told(start, "block", words, tuple(swapped(text) for text in words), f"{take.take_id}-guard"))
    start = 0
    while start + WINDOW <= len(p):
        if speed[start:start + WINDOW].max() < STILL:
            words = said("wait")
            found.append(Told(start, "idle", words, words, f"{take.take_id}-wait"))
            start += WINDOW
        else:
            start += 15
    return found


def convert_file(job: tuple[str, str, str]) -> tuple[str, int]:
    """One file of the archive -> its take, saved; returns (take id, windows told)."""
    source, name, out = job
    pc.configure(RunPaths.of(out))
    stem = re.sub(r"\W+", "-", Path(name).stem.replace("mf_crz_swd_static_", ""))
    track, take_id = keypoints(bones(Path(source), name)), f"{SOURCE}-{stem}"
    made = karate.fitted(track, np.isfinite(track).all(axis=(1, 2)), take_id, f"{SOURCE}-fighter", SOURCE)
    if made is None:
        return take_id, 0
    done, _ = made
    about = {"licence": LICENCE, "url": URL, "attribution": CREDIT, "file": Path(name).name}
    save(done, [], source=SOURCE, take_id=take_id, performer=f"{SOURCE}-fighter", caption="guards with a two-handed sword", rate=30.0, provenance=about)
    windows = told(profile_d21.load_take(Path(done["output"])))
    save(done, windows, source=SOURCE, take_id=take_id, performer=f"{SOURCE}-fighter", caption="guards with a two-handed sword", rate=30.0, provenance=about)
    return take_id, len(windows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--zip", type=Path, required=True, help="the archive's animation_data.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    names = sorted(name for name in zipfile.ZipFile(args.zip).namelist() if name.endswith(".CSV"))
    with ProcessPoolExecutor(args.workers) as pool:
        found = list(pool.map(convert_file, [(str(args.zip), name, str(args.out)) for name in names]))
    print(sum(n > 0 for _, n in found), "takes of", len(names), "files,", sum(n for _, n in found), "windows")


if __name__ == "__main__":
    main()
