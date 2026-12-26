"""People who are pushed and catch their balance, as takes that say what they show (24 December).

    python -m forge_motion.pushes --points FOLDER --force FORCE.npz --out RUN

Source: "Full Body Motion Capture of Single Individuals Following External Perturbations from Different Directions" (Zenodo 10512652,
CC BY 4.0; Chatagnon, Pontonnier, Olivier, Hoyet and Pettré, 2024). 21 adults stand and are pushed at the shoulder with a pole, 60
times each: from five sides, at three strengths. ``--points`` holds one npz a trial (``names``, ``points`` in metres, ``rate``), read
from its C3D file and named like S0_NI-PH90_1; ``--force`` holds the pole's force under the same names.

The markers sit on both sides of the elbows, wrists, knees and ankles, so those joints are the middles; the hips come from the pelvis
markers by Bell's proportions. The push is where the force rises, its side is in the trial's name, and whether the person takes a step
is measured. Left out are the pushes that hardly move the person and the trials whose window already shows the person walking off.
None is called a flinch: a flinch is a jolt of a tenth of a second, and 8% of these pass its rule (``exam_rules.hit_rule``)."""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.learn import keypoint_fit
from text2model_forge.learn.curation import convert as pc
from text2model_forge.learn.curation import profile_d21
from text2model_forge.learn.curation.paths import RunPaths

from . import karate
from .events import WINDOW
from .told import Told, save, swapped

SOURCE, LICENCE, URL = "inria-push-recovery", "CC BY 4.0", "https://doi.org/10.5281/zenodo.10512652"
CREDIT = ("Chatagnon, Pontonnier, Olivier, Hoyet and Pettré, Full Body Motion Capture of Single Individuals Following External Perturbations "
          "from Different Directions, Zenodo, 2024")
# The trial's angle: where the push comes from and where it sends the person (the person's own left and right).
WAYS = {0: ("from the right", "to the left"), 45: ("from behind on the right", "forward and to the left"), 90: ("from behind", "forward"),
        135: ("from behind on the left", "forward and to the right"), 180: ("from the left", "to the right")}
RISES_N, AT = 8.0, 45                         # the force that starts a push; the frame of the window it is put on
STEP, SWAY = 0.05, 0.06                       # a foot's way that is a step, and the head's way that can be seen (body heights)
CALM = 0.20                                   # the head's speed in the window's last half second, at most (body heights a second)
WHO = ("A person", "The character", "Someone", "The warrior", "A man", "A woman")


def keypoints(at: dict[str, np.ndarray]) -> np.ndarray:
    """(T, 23, 3): COCO-17 and ``karate.EXTRA`` from the markers of one trial."""
    unit = karate._unit
    front, back = (at["LFWT"] + at["RFWT"]) / 2, (at["LBWT"] + at["RBWT"]) / 2
    left = unit(at["LFWT"] - at["RFWT"])
    ahead = front - back
    ahead = unit(ahead - left * (ahead * left).sum(axis=1, keepdims=True))
    up = np.cross(ahead, left)
    width = np.linalg.norm(at["LFWT"] - at["RFWT"], axis=1, keepdims=True)
    trunk = unit((at["LSHO"] + at["RSHO"]) / 2 - (front + back) / 2)
    face = unit((at["LFHD"] + at["RFHD"] - at["LBHD"] - at["RBHD"]) / 2)
    crown = np.cross(face, unit(at["LFHD"] - at["RFHD"]))
    where = {"nose": (at["LFHD"] + at["RFHD"]) / 2 + 0.03 * face - 0.08 * crown}
    for side, s, way in (("l", "L", 1.0), ("r", "R", -1.0)):
        where |= {f"{side}_ear": (at[s + "FHD"] + at[s + "BHD"]) / 2 - 0.06 * crown, f"{side}_eye": at[s + "FHD"] - 0.05 * crown,
                  f"{side}_shoulder": at[s + "SHO"] - 0.05 * trunk, f"{side}_elbow": (at[s + "HUM"] + at[s + "RAD"]) / 2,
                  f"{side}_wrist": (at[s + "WRA"] + at[s + "WRB"]) / 2, f"{side}_hand": at[s + "CAR"],
                  f"{side}_hip": front + width * (way * 0.36 * left - 0.19 * ahead - 0.30 * up),
                  f"{side}_knee": (at[s + "KNE"] + at[s + "KNI"]) / 2, f"{side}_ankle": (at[s + "ANE"] + at[s + "ANI"]) / 2,
                  f"{side}_toe": at[s + "TOE"], f"{side}_heel": at[s + "HEE"]}
    return np.stack([where[name] for name in (*keypoint_fit.COCO17, *karate.EXTRA)], axis=1)


def begins(force: np.ndarray) -> int | None:
    """The sample at which the push starts: the last one before the peak that is under ``RISES_N``."""
    peak = int(np.nanargmax(force))
    under = np.flatnonzero(np.nan_to_num(force[:peak]) < RISES_N)
    return int(under[-1]) if force[peak] >= 3 * RISES_N and len(under) else None


def said(angle: int, strength: str, steps: bool) -> tuple[str, ...]:
    """The caption of a push and its other wordings."""
    origin, way = WAYS[angle]
    if steps:
        hard = " hard" if strength == "H" else ""
        ways = (f"is pushed{hard} {origin} and staggers {way}", f"is hit {origin} and stumbles {way}", f"is shoved {way} and catches the balance with a step",
                f"takes a hit {origin} and staggers", f"staggers {way} and catches the balance")
        plain = ("A person is hit and staggers.", "A person is pushed and catches the balance.")
    else:
        ways = (f"is pushed {origin} and sways {way}", f"is bumped {origin} and keeps the balance", f"takes a light hit {origin} and stays on the feet")
        plain = ("A person is pushed and sways.",)
    texts = [f"{who} {text}." for text in ways for who in WHO]
    return (*texts, *plain, *plain)


def told(take: profile_d21.Take, start: int, angle: int, strength: str, part: str) -> list[Told]:
    """The window of the push that starts at frame ``start``, or none where the person hardly moves, moves on, or the trial is short."""
    p = take.positions / take.h
    at = {joint.semantic: n for n, joint in enumerate(take.spec.joints) if joint.semantic}
    first = min(start - AT, len(p) - WINDOW)
    if first < 0 or start - first > WINDOW - 45:
        return []
    after = slice(start, first + WINDOW)
    head = np.linalg.norm(p[after, at["head"]] - p[start, at["head"]], axis=1).max()
    ending = np.linalg.norm(np.diff(p[first + WINDOW - 16:first + WINDOW, at["head"]], axis=0), axis=1) * take.clip.fps
    if head < SWAY or ending.max() > CALM:
        return []
    steps = max(float(np.linalg.norm(p[after, at[f"foot_{side}"], :2] - p[start, at[f"foot_{side}"], :2], axis=1).max()) for side in "lr") >= STEP
    words = said(angle, strength, steps)
    return [Told(first, "hit_react", words, tuple(swapped(text) for text in words), part)]


def convert_file(job: tuple[str, str, str]) -> tuple[str, int]:
    """One trial -> its take, saved; returns (take id, windows told)."""
    file, force_file, out = Path(job[0]), job[1], job[2]
    pc.configure(RunPaths.of(out))
    person, _, strength, angle, _ = re.fullmatch(r"(S\d+)_(NI|SI)-P([LMH])(\d+)_(\d)", file.stem).groups()
    with np.load(file, allow_pickle=False) as data, np.load(force_file, allow_pickle=False) as forces:
        rate, at = float(data["rate"]), {str(name): data["points"][:, n].astype(np.float64) for n, name in enumerate(data["names"])}
        push = begins(forces[file.stem])
    take_id, performer = f"{SOURCE}-{file.stem}", f"{SOURCE}-{person}"
    if push is None:
        return take_id, 0
    made = karate.fitted(*karate.at_30(keypoints(at), rate), take_id, performer, SOURCE)
    if made is None:
        return take_id, 0
    done, first = made
    about = {"licence": LICENCE, "url": URL, "attribution": CREDIT, "file": file.stem}
    keep = {"source": SOURCE, "take_id": take_id, "performer": performer, "caption": f"pushed at the shoulder, {strength} {angle}", "rate": rate}
    save(done, [], provenance=about, **keep)
    windows = told(profile_d21.load_take(Path(done["output"])), round(push / rate * karate.FPS) - first, int(angle), strength, f"{strength}{angle}")
    save(done, windows, provenance=about, **keep)
    return take_id, len(windows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--force", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default="", help="only trials whose name has this")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = [path for path in sorted(args.points.glob("*.npz")) if re.search(args.only, path.name)]
    with ProcessPoolExecutor(args.workers) as pool:
        found = list(pool.map(convert_file, [(str(path), str(args.force), str(args.out)) for path in files], chunksize=4))
    print(sum(n for _, n in found), "pushes that show, of", len(files), "trials")


if __name__ == "__main__":
    main()
