"""The exam: a fixed evaluation of a T2 checkpoint, the same at every checkpoint of every run.

    python -m forge_motion.exam --run RUN [--checkpoint best] [--seeds 1,2,3]

It samples each action's canonical caption on fixed rigs that never enter training, with fixed
seeds, measures every clip with the locomotion rules of ``docs/data-curation-plan.md`` section 7.5
(in body heights, from the clip itself), renders GIFs of the headline pairs and writes:

* ``RUN/exam/step_NNNNNNN/metrics.json`` and the raw clips (``*.npz``);
* ``RUN/exam/summary.json``, one entry per examined checkpoint, with pass counts per rig and action
  and the milestone gate;
* ``RUN/exam/index.html``, the progress page: latest checkpoint against the previous one.

The rigs: the warrior and two Forge humanoid fixtures from the frozen D5 exam set, and the dataset's
own test-split skeleton with the most windows. Earlier runs can still be read without a D5 manifest.
The numbers are a screen; the owner's look at the GIFs is the verdict.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import time
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, standing_height

from .features import features_to_clip
from .manifest import EXAM_FIXTURES, data_root, fixture_rigs

ACTIONS_DEFAULT = {"walk_forward": "A person walks forward.", "walk_in_place": "A person walks in place.",
                   "idle": "A person stands still."}
GATE_RIGS = ("warrior", "forge-l1-01")          # the milestone needs both: the warrior and a second rig


def _semantic_index(spec: ArticulationSpec) -> dict[str, int]:
    return {j.semantic: i for i, j in enumerate(spec.joints) if j.semantic}


def _lift_events(height: np.ndarray, *, rise: float = 0.02, rearm: float = 0.005) -> list[int]:
    events, armed = [], True
    for frame, value in enumerate(height):
        if armed and value > rise:
            events.append(frame)
            armed = False
        elif not armed and value < rearm:
            armed = True
    return events


FACING_WINDOW_S = 1.0       # about one step cycle


def measure(spec: ArticulationSpec, clip: MotionClip) -> dict:
    """Locomotion measurements in body heights (h) and seconds, from the clip alone."""
    world = clip_world(spec, clip)[..., :3, 3]
    height = standing_height(spec)
    world = world / height
    index = _semantic_index(spec)
    root = world[:, index.get("pelvis", next(i for i, j in enumerate(spec.joints) if j.parent_id is None))]
    seconds = (clip.frames - 1) / clip.fps
    lateral = world[:, index["thigh_l"]] - world[:, index["thigh_r"]] if {"thigh_l", "thigh_r"} <= set(index) else None
    if lateral is None:
        forward = np.array([0.0, -1.0])
        heading = np.zeros(clip.frames)
    else:
        # The facing over the first FACING_WINDOW_S, and its change smoothed over as long: a walk's hips swing several
        # degrees each step, and read at frame 0 they turned a straight 2 h walk into 0.2 h of drift (reviewer,
        # 11 December: 14 of 60 synthetic walks passed, 53 of 60 with the facing averaged).
        angles = np.unwrap(np.arctan2(lateral[:, 1], lateral[:, 0]))
        n = max(1, min(clip.frames, int(round(FACING_WINDOW_S * clip.fps))))
        start = float(angles[:n].mean())
        forward = np.array([np.sin(start), -np.cos(start)])
        heading = np.convolve(angles, np.ones(n) / n, mode="valid") - start
    travel = root[-1, :2] - root[0, :2]
    side = np.array([-forward[1], forward[0]])
    path = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1).sum()
    ankles = [index[s] for s in ("foot_l", "foot_r") if s in index]
    result = {"forward_h": float(travel @ forward), "lateral_h": float(abs(travel @ side)),
              "heading_max_deg": float(np.degrees(np.abs(heading).max())),
              "horizontal_range_h": float(np.linalg.norm(np.ptp(root[:, :2], axis=0))),
              "mean_speed_h_s": float(path / seconds), "root_height_range_h": float(np.ptp(root[:, 2]))}
    if len(ankles) == 2:
        z = world[:, ankles, 2]
        base = np.percentile(z, 5, axis=0)
        above = z - base
        events = sorted((f, side_index) for side_index in range(2) for f in _lift_events(above[:, side_index]))
        alternations = sum(1 for a, b in zip(events, events[1:]) if a[1] != b[1]) + (1 if events else 0)
        speed = np.linalg.norm(np.diff(world[:, ankles, :2], axis=0), axis=-1) * clip.fps
        planted = (above[1:] < 0.025) & (above[:-1] < 0.025)
        contact = planted & (speed < 0.18)
        near = (above[1:] < 0.03) & (above[:-1] < 0.03)
        result.update({"lift_events": len(events), "alternating_lifts": alternations,
                       "max_lift_h": above.max(axis=0).tolist(),
                       "both_feet_contact_fraction": float(contact.all(axis=1).mean()),
                       "ankle_slide_p95_h_s": float(np.percentile(speed[near], 95)) if near.any() else 0.0,
                       "ground_penetration_h": float(max(0.0, -(z.min() - np.percentile(z.min(axis=1), 5))))})
    acceleration = np.diff(world, n=2, axis=0) * clip.fps ** 2
    result["jitter_p95_h_s2"] = float(np.percentile(np.linalg.norm(acceleration, axis=-1), 95))
    return result


def passes(action: str, m: dict) -> bool:
    """The basic check per action (data-curation-plan 7.5 rules, applied to generated clips)."""
    if "alternating_lifts" not in m:
        return False
    if action == "walk_forward":
        return (m["forward_h"] >= 0.25 and m["heading_max_deg"] <= 30 and m["lateral_h"] <= 0.15
                and m["alternating_lifts"] >= 2 and m["mean_speed_h_s"] <= 1.6)
    if action == "walk_in_place":
        return (m["horizontal_range_h"] <= 0.12 and m["alternating_lifts"] >= 2 and min(m["max_lift_h"]) >= 0.03
                and m["heading_max_deg"] <= 30)
    if action == "idle":
        return (m["horizontal_range_h"] <= 0.10 and m["lift_events"] == 0 and m["both_feet_contact_fraction"] >= 0.8
                and m["heading_max_deg"] <= 60)                    # a body turned half round on the spot does not stand (22 December)
    return False


def exam_rigs(meta: dict) -> dict[str, ArticulationSpec]:
    """Use D5's verified rigs when available and keep the pre-D5 path for older runs."""
    rigs: dict[str, ArticulationSpec] = {}
    folder = data_root() / "train" / "exam-set-v1"
    if (folder / "exam_set.json").is_file():
        from .baseline import load_exam_set

        _, verified, _ = load_exam_set(folder)
        required = ("warrior", *EXAM_FIXTURES)
        missing = [key for key in required if key not in verified]
        if missing:
            raise ValueError(f"D5 exam rigs missing or failing their hash check: {', '.join(missing)}")
        for key in required:
            rigs[key] = ArticulationSpec.model_validate_json(verified[key].read_text(encoding="utf-8"))
    else:
        warrior = data_root() / "any-motion-20261202" / "warrior_centred_spec.json"
        if warrior.exists():
            rigs["warrior"] = ArticulationSpec.model_validate_json(warrior.read_text(encoding="utf-8"))
        fixtures = dict(fixture_rigs())
        for key in EXAM_FIXTURES:
            rigs[key] = fixtures[key]
    cache = Path(meta["cache"])
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    test = [c for c in index["clips"] if c.get("split") == "test" and c.get("rig") == "native"]
    if test:
        counts: dict[str, int] = {}
        for c in test:
            counts[c["skeleton"]] = counts.get(c["skeleton"], 0) + 1
        key = max(counts, key=counts.get)
        with np.load(cache / index["skeletons"][key]["file"], allow_pickle=False) as data:
            rigs["dataset-test"] = ArticulationSpec.model_validate_json(str(data["spec_json"]))
    return rigs


def exam_prompts(meta: dict) -> dict[str, str]:
    index = json.loads((Path(meta["cache"]) / "index.json").read_text(encoding="utf-8"))
    prompts = {}
    for clip in index["clips"]:
        if clip.get("action") and clip.get("caption"):
            prompts.setdefault(clip["action"], clip["caption"])
    return prompts or dict(ACTIONS_DEFAULT)


def run_exam(run: Path, checkpoint: str | None = None, *, seeds: tuple[int, ...] = (1, 2, 3), gifs: bool = True,
             device: str = "cuda", cfg: float = 3.0, log=print, plant: bool = False) -> dict:
    from .train import generate, load_generator

    run = Path(run)
    model, meta, stats, path = load_generator(run, checkpoint, device)
    step = int(__import__("torch").load(path, map_location="cpu", weights_only=True)["step"])
    if meta.get("release_cache"):
        from .exam_release import run_release_exam

        return run_release_exam(run, path, step, model, meta, stats, seeds=seeds, gifs=gifs, device=device, cfg=cfg, log=log,
                                plant=plant)
    rigs, prompts = exam_rigs(meta), exam_prompts(meta)
    label = ("best" if path.name == "best.pt" else f"step_{step:07d}") + ("" if cfg == 3.0 else f"_cfg{cfg:g}")
    out = run / "exam" / label
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows, text_cache = [], {}
    actions = sorted(prompts)
    for rig, spec in rigs.items():
        for seed in seeds:
            features = generate(model, meta, stats, spec, [prompts[a] for a in actions], seed=seed, device=device,
                                cfg=cfg, text_cache=text_cache)
            for action, feature in zip(actions, features):
                clip = features_to_clip(spec, feature, name=f"{rig} {action} {seed}", source=f"forge-t2:{path.name}",
                                        licence=meta["licence"]["use"])
                clip.save(out / f"{rig}_{action}_{seed}.npz")
                m = measure(spec, clip)
                rows.append({"rig": rig, "action": action, "seed": seed, "pass": passes(action, m), **m})
    counts: dict[str, dict[str, list[int]]] = {}
    for row in rows:
        cell = counts.setdefault(row["rig"], {}).setdefault(row["action"], [0, 0])
        cell[0] += int(row["pass"])
        cell[1] += 1
    need = math.ceil(2 * len(seeds) / 3)
    gate_rigs = [r for r in GATE_RIGS if r in counts]
    gate = {action: all(r in counts and counts[r][action][0] >= need for r in GATE_RIGS) for action in actions}
    images = []
    if gifs:
        from text2model_forge.learn.previews import motion_gif

        for rig in [r for r in GATE_RIGS if r in rigs]:
            for action in actions:
                clip = MotionClip.load(out / f"{rig}_{action}_{seeds[0]}.npz")
                image = out / f"{rig}_{action}_{seeds[0]}.gif"
                motion_gif((rigs[rig], clip), image, size_px=280, title=f"{label} · {rig} · {prompts[action]}")
                images.append(image.relative_to(run / "exam").as_posix())
    characters = None
    if getattr(model.net, "v2", False):          # the character exam needs the v2 inputs (plan "Characters from words")
        from . import exam_archetypes

        def one(spec, prompt, seed, props):
            feature = generate(model, meta, stats, spec, [prompt], seed=seed, device=device, cfg=cfg, frames=int(meta.get("window", 120)),
                               text_cache=text_cache, props=props)[0]
            return features_to_clip(spec, feature, name=f"archetype {seed}", source=f"forge-t2:{path.name}",
                                    licence=meta["licence"]["use"])

        try:
            characters = exam_archetypes.run(one, seeds=seeds)
        except Exception as error:               # never stop a training run; the page says what failed
            log(f"character exam failed: {type(error).__name__}: {error}")
            characters = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
    result = {"label": label, "step": step, "checkpoint": path.name, "cfg": cfg, "seeds": list(seeds), "prompts": prompts,
              "rigs": sorted(rigs), "passes": counts, "gate_rigs": gate_rigs, "gate_needs": f"{need}/{len(seeds)}",
              "gate_by_action": gate, "gate_numeric_pass": bool(gate) and all(gate.values()), "gifs": images,
              "seconds": round(time.monotonic() - started, 1), "samples": rows, "characters": characters}
    (out / "metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    summary_path = run / "exam" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
    summary = [s for s in summary if s["label"] != label] + [{k: v for k, v in result.items() if k != "samples"}]
    summary.sort(key=lambda s: (s["label"].startswith("best"), s["step"], s["label"]))
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_page(run, summary)
    log(f"exam {label}: " + ", ".join(f"{rig} " + " ".join(f"{a}={c[0]}/{c[1]}" for a, c in sorted(cells.items()))
                                     for rig, cells in counts.items())
        + f"; gate {'PASS' if result['gate_numeric_pass'] else 'not yet'} ({result['seconds']} s)")
    return result


def write_page(run: Path, summary: list[dict]) -> Path:
    """The progress page: every examined checkpoint, newest first, with GIFs of the gate rigs."""
    parts = ["<!DOCTYPE html><meta charset='utf-8'><title>Training progress</title>",
             "<style>body{font:14px system-ui;margin:24px;max-width:1300px}table{border-collapse:collapse}"
             "td,th{border:1px solid #ccc;padding:4px 8px;text-align:center}.ok{background:#dff3df}"
             ".no{background:#f6dede}img{width:280px;margin:4px}</style>",
             f"<h1>{html.escape(run.name)}: exam at each checkpoint</h1>",
             "<p>Each cell is passes / samples for the basic check (data-curation-plan 7.5 rules on the generated "
             "clip). The gate needs two of three seeds on the warrior and on forge-l1-01 for every action. "
             "Numbers screen; your look at the GIFs decides.</p>"]
    for entry in reversed(summary):
        parts.append(f"<h2>{html.escape(entry['label'])} &middot; gate "
                     f"{'PASS' if entry['gate_numeric_pass'] else 'not yet'}</h2>")
        actions = sorted(entry["prompts"])
        parts.append("<table><tr><th>rig</th>" + "".join(f"<th>{html.escape(a)}</th>" for a in actions) + "</tr>")
        for rig, cells in entry["passes"].items():
            row = "".join(f"<td class='{'ok' if c[0] * 3 >= 2 * c[1] else 'no'}'>{c[0]}/{c[1]}</td>"
                          for c in (cells.get(a, [0, 0]) for a in actions))
            parts.append(f"<tr><td>{html.escape(rig)}</td>{row}</tr>")
        parts.append("</table><div>" + "".join(f"<img src='{html.escape(g)}' loading='lazy'>" for g in entry["gifs"])
                     + "</div>")
        if entry.get("characters"):
            from .exam_archetypes import section_html

            parts.append(section_html(entry["characters"]))
    page = run / "exam" / "index.html"
    page.write_text("\n".join(parts), encoding="utf-8")
    return page


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.exam")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", help="latest (default), best, or an ema_*.pt file")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--no-gifs", action="store_true")
    parser.add_argument("--cfg", type=float, default=3.0, help="classifier-free guidance scale for sampling")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plant", action="store_true", help="plant feet as delivery does (ik.plant_feet) before scoring")
    args = parser.parse_args()
    result = run_exam(args.run, args.checkpoint, seeds=tuple(int(s) for s in args.seeds.split(",")),
                      gifs=not args.no_gifs, device=args.device, cfg=args.cfg, plant=args.plant)
    print(json.dumps({k: v for k, v in result.items() if k not in ("samples", "cases")}, indent=1))


if __name__ == "__main__":
    main()
