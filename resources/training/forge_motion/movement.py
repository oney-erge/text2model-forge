"""The movement band: does a clip move like a real one? (plan of 20 December, section 4.1)

A clip can pass its action rule and still slide on the floor or shake. Three numbers say so without a mesh, and each is
compared with what real clips of the same body kind do:

* ``foot_slide``: horizontal speed of a foot near the ground, in body heights a second (95th percentile over the frames;
  the formulation of ``articulation.metrics.contact_signals``, which weights speed by how low the foot is).
* ``jerk``: the third difference of the joint positions in body heights per second cubed (median over the frames, mean
  over the joints). It is high for a fast action, so the band is a bound, not a target.
* ``jitter``: the share of the joint angles' spectral energy above 8 Hz.

The band of a family is, for each number, the highest of its sources' 95th percentiles over their real (motion-capture)
training clips: sources capture differently (20 December: 26 of 31 clean validation clips of one source and 17 of 33 of
another were above a band pooled over all of them), and a clip that does what any real source does is inside. Where an
action has at least 30 clips its own band is used, so a walk is held to what real walks do and not to what real kicks
do. A family with fewer than 20 real clips (the creatures) takes its band from its training clips of any kind,
retargeted or authored, and the band says so. A clip is inside the band when every number is within 1.5 times its limit
(checked on 20 December on 150 clean and 150 damaged validation clips of each kind: 8% of the clean ones are outside,
and every clip damaged by foot skate or jitter), and a number that does not apply (a body with no feet) is left out.

    python -m forge_motion.movement band --cache CACHE --out band.json [--per-family 400]
    python -m forge_motion.movement score --run RUN --band band.json [--exam coverage]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, standing_height
from text2model_forge.articulation.skeletons import effectors

METRICS = ("foot_slide", "jerk", "jitter")
CUTOFF_HZ = 8.0
CRITICAL = 0.03             # a foot is "down" within this many body heights of its lowest height in the clip
PERCENTILE = 95.0
FEWEST_FOR_FAMILY = 20
FEWEST_FOR_ACTION = 30
MARGIN = 1.5                # a clip is inside when each number is within this many times its limit
FEWEST_FOR_SOURCE = 15      # clips a source needs, in a family or an action, to set a limit of its own
PER_SOURCE = 400            # clips measured for each source of a family
BAND_FILE = Path(__file__).with_name("movement_band.json")      # made by ``band`` from the training cache
SETTLE_SIGMAS = (0.7, 1.0, 1.5)                                  # frames at 30 fps, lightest first


def movement_numbers(spec: ArticulationSpec, clip: MotionClip) -> dict[str, float | None]:
    """The three numbers of one clip, or None where they do not apply (no feet, too few frames)."""
    frames, fps = clip.frames, clip.fps
    height = standing_height(spec) or 1.0
    positions = joint_positions(clip_world(spec, clip))                       # (T, J, 3), z up
    out: dict[str, float | None] = {"foot_slide": None, "jerk": None, "jitter": None}
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    feet = [index[j] for j in effectors(spec, "foot") + effectors(spec, "paw") if j in index]
    if feet and frames > 1:
        foot = positions[:, feet]
        low = (foot[..., 2] - foot[..., 2].min(axis=0, keepdims=True)) / height
        weight = np.where(low < CRITICAL, 2.0 - np.power(2.0, low / CRITICAL), 0.0)
        speed = np.zeros(low.shape)
        speed[1:] = np.linalg.norm(np.diff(foot[..., :2], axis=0), axis=2) * fps / height
        out["foot_slide"] = float(np.percentile((speed * weight).max(axis=1), PERCENTILE))
    if frames >= 7:
        scaled = positions / height
        third = scaled[3:] - 3 * scaled[2:-1] + 3 * scaled[1:-2] - scaled[:-3]
        out["jerk"] = float(np.median(np.linalg.norm(third, axis=2).mean(axis=1)) * fps ** 3)
    if frames >= 16 and fps > 2 * CUTOFF_HZ:
        xyz, w = clip.rotations[..., :3], clip.rotations[..., 3]
        angles = 2.0 * np.arctan2(np.linalg.norm(xyz, axis=-1), np.abs(w))     # (T, J), stable near zero
        spectrum = np.abs(np.fft.rfft(angles - angles.mean(axis=0), axis=0)) ** 2
        frequency = np.fft.rfftfreq(frames, d=1.0 / fps)
        total = spectrum[1:].sum()
        out["jitter"] = float(spectrum[frequency > CUTOFF_HZ].sum() / total) if total > 1e-12 else 0.0
    return out


def _percentiles(rows: list[dict], fewest: int) -> dict:
    """Each number's limit: the highest 95th percentile of any source with enough clips, or of all of them pooled when
    no source has."""
    entry: dict = {"clips": len(rows)}
    sources = {row.get("source_id") for row in rows}
    for metric in METRICS:
        limits = []
        for source in sources:
            values = [row[metric] for row in rows if row.get("source_id") == source and row.get(metric) is not None]
            if len(values) >= FEWEST_FOR_SOURCE:
                limits.append(float(np.percentile(values, PERCENTILE)))
        pooled = [row[metric] for row in rows if row.get(metric) is not None]
        entry[metric] = max(limits) if limits else (float(np.percentile(pooled, PERCENTILE)) if len(pooled) >= fewest else None)
    return entry


def make_band(rows: list[dict]) -> dict:
    """``rows``: {"family", "action", "source_id", "basis", **numbers}. Per family: each number's limit, the basis of the
    rows ("real" or "training"), and per action the same where it has enough rows."""
    band: dict[str, dict] = {}
    for family in sorted({row["family"] for row in rows}):
        mine = [row for row in rows if row["family"] == family]
        entry = {**_percentiles(mine, FEWEST_FOR_FAMILY), "basis": mine[0].get("basis", "real"), "actions": {}}
        for action in sorted({row["action"] for row in mine}):
            theirs = [row for row in mine if row["action"] == action]
            if len(theirs) >= FEWEST_FOR_ACTION:
                entry["actions"][action] = _percentiles(theirs, FEWEST_FOR_ACTION)
        band[family] = entry
    return band


def limits_for(band: dict, family: str, action: str | None = None, size: float = 1.0) -> dict | None:
    """The three limits of an action (or its family's); None for a family with no band.

    Where a family was measured on made-up clips (basis "training"), a calm action's limit is that of a drawn curve: a standing bird
    was allowed a jerk of 0.2, and 48 clips of 48 were called shaking that move less than a real person standing still (24 December).
    Such a limit is never held below what the quietest real recordings show, people standing idle. ``size``: the body's length over its
    standing height, because a snake or a spider is measured against a height that is a small part of it."""
    own = band.get(family)
    if own is None:
        return None
    limits = {metric: own.get(metric) for metric in METRICS}
    limits.update({k: v for k, v in own.get("actions", {}).get(action, {}).items() if k in METRICS and v is not None})
    quiet = band.get("humanoid", {}).get("actions", {}).get("idle")
    if own.get("basis") == "training" and quiet:
        for metric in METRICS:
            if limits[metric] is not None and quiet.get(metric) is not None:
                limits[metric] = max(limits[metric], quiet[metric] * (1.0 if metric == "jitter" else size))
    return limits


def size_of(spec: ArticulationSpec) -> float:
    from text2model_forge.learn.synth.judge import body_scale

    return max(1.0, body_scale(spec) / (standing_height(spec) or 1.0))


def inside_band(numbers: dict, band: dict, family: str, action: str | None = None, size: float = 1.0) -> bool | None:
    """Whether every applicable number is within the action's band (or the family's); None for a family with no band."""
    limits = limits_for(band, family, action, size)
    if limits is None:
        return None
    return all(numbers.get(metric) is None or limits.get(metric) is None or numbers[metric] <= MARGIN * limits[metric]
               for metric in METRICS)


def smooth_clip(clip: MotionClip, sigma: float) -> MotionClip:
    """``clip`` with a Gaussian of ``sigma`` frames over time on its joint rotations and root path; the ends are held."""
    if not sigma:
        return clip
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()

    def filtered(values: np.ndarray) -> np.ndarray:
        pad = np.concatenate([np.repeat(values[:1], radius, 0), values, np.repeat(values[-1:], radius, 0)])
        return sum(k * pad[n:n + len(values)] for n, k in enumerate(kernel))

    rotations = clip.rotations.copy()
    for t in range(1, len(rotations)):                    # a quaternion and its negative are one turn: keep one sign
        rotations[t][np.sum(rotations[t] * rotations[t - 1], axis=-1) < 0] *= -1
    rotations = filtered(rotations)
    rotations /= np.linalg.norm(rotations, axis=-1, keepdims=True)
    translations = None if clip.translations is None else filtered(clip.translations)
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, translations=translations,
                      root_translation=filtered(clip.root_translation), name=clip.name, source=clip.source, licence=clip.licence)


def load_band(path: Path = BAND_FILE) -> dict | None:
    return json.loads(Path(path).read_text(encoding="utf-8"))["band"] if Path(path).is_file() else None


def settle(spec: ArticulationSpec, action: str, clip: MotionClip, *, band: dict | None = None,
           rule=None) -> tuple[MotionClip, float]:
    """A sampled clip smoothed no more than it needs, and by how much (frames; 0 means untouched).

    T2's samples shake from frame to frame: on 21 December 54% of its coverage tries moved like real clips (the median jerk
    was 1.9 times a real clip's limit for people and over 100 times for spiders). The lightest smoothing that brings a clip
    inside the band is taken, and never one that loses the action's rule: on the same tries 94% were inside afterwards and
    the rules passed 75.2% (74.9% before). A clip already inside, or a body with no band, is left as it is."""
    from .exam_rules import score

    band = load_band() if band is None else band
    if band is None:
        return clip, 0.0
    rule = rule or score
    family = spec.family
    size = size_of(spec)
    inside = lambda moved: inside_band(movement_numbers(spec, moved), band, family, action, size)     # noqa: E731
    if inside(clip) is not False:
        return clip, 0.0
    passed = rule(spec, family, action, clip)["pass"]
    chosen, used = clip, 0.0
    for sigma in SETTLE_SIGMAS:
        smoothed = smooth_clip(clip, sigma)
        if passed and not rule(spec, family, action, smoothed)["pass"]:
            continue                                                         # never at the price of the action
        chosen, used = smoothed, sigma
        if inside(smoothed):
            break
    return chosen, used


def real_rows(index: dict, per_source: int = PER_SOURCE, seed: int = 0) -> list[dict]:
    """Numbers of real (motion-capture) training windows of a T2 cache, up to ``per_source`` of each source of each
    family. A family with fewer than ``FEWEST_FOR_FAMILY`` real windows is measured on all its training windows."""
    from text2model_forge.learn.motion_features import features_to_clip

    rng = np.random.default_rng(seed)
    specs: dict[str, ArticulationSpec] = {}
    real: dict[str, list[dict]] = {}
    anything: dict[str, list[dict]] = {}
    for clip in index["clips"]:
        if clip["split"] == "train":
            anything.setdefault(clip["family"], []).append(clip)
            if clip.get("source_style", "mocap") == "mocap" and not clip.get("derived"):
                real.setdefault(clip["family"], []).append(clip)
    chosen = {family: (real[family], "real") if len(real.get(family, [])) >= FEWEST_FOR_FAMILY else (clips, "training")
              for family, clips in anything.items()}
    rows = []
    for family, (all_clips, basis) in sorted(chosen.items()):
        by_source: dict[str, list[dict]] = {}
        for clip in all_clips:
            by_source.setdefault(clip.get("source_id") or "", []).append(clip)
        clips = [c for _, group in sorted(by_source.items()) for c in (group[int(n)] for n in sorted(rng.permutation(len(group))[:per_source]))]
        for clip in clips:
            key = clip["skeleton"]
            if key not in specs:
                with np.load(index["skeletons"][key]["file"], allow_pickle=False) as data:
                    specs[key] = ArticulationSpec.model_validate_json(str(data["spec_json"]))
            features = np.load(clip["file"]).astype(np.float64)
            moved = features_to_clip(specs[key], features, name=clip["row_id"])
            rows.append({"family": family, "action": clip["action"], "source_id": clip.get("source_id"), "basis": basis,
                         **movement_numbers(specs[key], moved)})
    return rows


def score_tries(run: Path, band: dict, exam: str = "coverage") -> dict:
    """The share of a run's saved tries inside the band, by family, and of the passing tries among them."""
    from .baseline import load_exam_set
    from .manifest import data_root

    folder = Path(run) / "exam"
    saved = json.loads((folder / f"{exam}.json").read_text(encoding="utf-8"))
    _, rigs, _ = load_exam_set(data_root() / "train" / "exam-set-v1")
    specs = {key: ArticulationSpec.model_validate_json(p.read_text(encoding="utf-8")) for key, p in rigs.items()}
    totals: dict[str, dict] = {}
    for row in saved["rows"]:
        for verdict, name in zip(row["by_seed"], row["files"]):
            clip = MotionClip.load(folder / exam / name)
            inside = inside_band(movement_numbers(specs[row["rig"]], clip), band, row["family"], row["action"])
            entry = totals.setdefault(row["family"], {"tries": 0, "inside": 0, "passed": 0, "passed_inside": 0})
            entry["tries"] += 1
            entry["inside"] += bool(inside)
            if verdict:
                entry["passed"] += 1
                entry["passed_inside"] += bool(inside)
    for entry in totals.values():
        entry["inside_rate"] = round(entry["inside"] / entry["tries"], 3)
        entry["passed_inside_rate"] = round(entry["passed_inside"] / entry["passed"], 3) if entry["passed"] else None
    done = sum(e["passed_inside"] for e in totals.values()), sum(e["passed"] for e in totals.values())
    return {"run": Path(run).name, "exam": exam, "families": totals,
            "delivered_inside_rate": round(done[0] / done[1], 3) if done[1] else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("band")
    b.add_argument("--cache", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--per-source", type=int, default=PER_SOURCE)
    s = sub.add_parser("score")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--band", type=Path, required=True)
    s.add_argument("--exam", default="coverage")
    args = parser.parse_args()
    if args.command == "band":
        index = json.loads((args.cache / "index.json").read_text(encoding="utf-8"))
        rows = real_rows(index, args.per_source)
        band = make_band(rows)
        args.out.write_text(json.dumps({"percentile": PERCENTILE, "cutoff_hz": CUTOFF_HZ, "band": band}, indent=1), encoding="utf-8")
        print(json.dumps({f: {k: v for k, v in e.items() if k != "actions"} | {"actions": len(e["actions"])}
                          for f, e in band.items()}, indent=1))
    else:
        band = json.loads(args.band.read_text(encoding="utf-8"))["band"]
        result = score_tries(args.run, band, args.exam)
        (args.run / "exam" / f"movement-{args.exam}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
